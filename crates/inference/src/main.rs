// CLI thin wrapper: all inference lives in the shared `tsumugi_ggml` library
// so the binary never compiles the modules twice.
use tsumugi_ggml::{
    audio, chord_decode, chord_front, chord_song, chord_stack, chords,
    refined::{annotations, beat_decode, encoder, frame_head, key_head},
    weights,
};

use safetensors::SafeTensors;
use std::{
    error::Error,
    fs,
    io::{self, Write},
    path::Path,
    time::Instant,
};
use tsumugi_ggml::genres::{Config, GenreGraph};

fn main() {
    if let Err(error) = run() {
        eprintln!("{error}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let [command, input] = args.as_slice()
        && command == "bundle-info"
    {
        return bundle_info(Path::new(input));
    }
    if let [command, input] = args.as_slice()
        && command == "beat-decode"
    {
        let bytes = fs::read(input)?;
        if bytes.len() % (51 * 4) != 0 {
            return Err("beat logits require 51 FP32 values per frame".into());
        }
        let logits: Vec<_> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|row| f32::from_le_bytes(*row))
            .collect();
        let grid = beat_decode::track(&logits);
        println!(
            "{}",
            serde_json::json!({"beats":grid.beats,"downbeats":grid.downbeats,"bars":grid.bars,"meters":grid.meters})
        );
        return Ok(());
    }
    if let [command, model, audio, annotations, threads] = args.as_slice()
        && command == "chords-wav-logits"
    {
        let bytes = fs::read(Path::new(model))?;
        let weights = weights::Weights::parse(&bytes)?;
        weights.check_bundle("tsumugi-chords")?;
        let info = serde_json::from_slice(&fs::read(annotations)?)?;
        let wave = audio::Audio::open(Path::new(audio))?.stereo(25600);
        let vals = chord_song::logits(&weights, wave, &info, positive_threads(threads)?)?;
        let mut out = io::BufWriter::with_capacity(64 * 1024, io::stdout().lock());
        for value in vals {
            out.write_all(&value.to_le_bytes())?;
        }
        out.flush()?;
        return Ok(());
    }
    if let [command, model, refined, audio, threads] = args.as_slice()
        && command == "chords-wav"
    {
        return chord_song::run(
            Path::new(model),
            Path::new(refined),
            Path::new(audio),
            positive_threads(threads)?,
        );
    }
    if let [command, tables, input, info] = args.as_slice()
        && command == "chord-decode"
    {
        let bytes = fs::read(input)?;
        if bytes.len() % (4 * chords::CLASSES) != 0 {
            return Err("invalid raw chord logits".into());
        }
        let logits: Vec<_> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        let info = serde_json::from_slice(&fs::read(info)?)?;
        let file = fs::File::open(Path::new(tables))?;
        // SAFETY: the bundle is read-only for the duration of this call.
        let map = unsafe { memmap2::Mmap::map(&file)? };
        let weights = weights::Weights::parse(&map)?;
        let data = chord_decode::Decoder::from_bundle(&weights)?.run(&logits, &info)?;
        println!("{}", serde_json::to_string(&data)?);
        return Ok(());
    }
    if let [command, model, audio, threads] = args.as_slice()
        && command == "refined-annotations"
    {
        let wave = encoder::load_wav(Path::new(audio))?;
        let result = annotations::run(Path::new(model), &wave, positive_threads(threads)?)?;
        println!("{}", serde_json::to_string(&result)?);
        return Ok(());
    }
    if let [command, model, data, threads] = args.as_slice()
        && command == "key-head-f32"
    {
        let input = fs::read(data)?;
        let threads = positive_threads(threads)?;
        let file = fs::File::open(Path::new(model))?;
        // SAFETY: the bundle is read-only for the duration of this call.
        let map = unsafe { memmap2::Mmap::map(&file)? };
        let weights = weights::Weights::parse(&map)?;
        weights.check_bundle("sheetsage2-refined")?;
        let values = key_head::run_weighted_namespaced(
            weights::REFINED_KEY_PREFIX,
            &weights,
            &key_head::KeyInputs::from_safetensors(&SafeTensors::deserialize(&input)?)?,
            threads,
            2.0,
        )?;
        let mut out = io::BufWriter::with_capacity(64 * 1024, io::stdout().lock());
        for value in values {
            out.write_all(&value.to_le_bytes())?;
        }
        out.flush()?;
        return Ok(());
    }
    if let [command, first, second, third, threads] = args.as_slice() {
        match command.as_str() {
            "frame-head-f32" => {
                let data = fs::read(third)?;
                let file = SafeTensors::deserialize(&data)?;
                let states = load_view(&file, "states")?;
                let threads = positive_threads(threads)?;
                let file = fs::File::open(Path::new(second))?;
                // SAFETY: the bundle is read-only for the duration of this call.
                let map = unsafe { memmap2::Mmap::map(&file)? };
                let weights = weights::Weights::parse(&map)?;
                weights.check_bundle("sheetsage2-refined")?;
                let namespace = match first.as_str() {
                    "beat" => weights::REFINED_BEAT_PREFIX,
                    "melody" => weights::REFINED_MELODY_PREFIX,
                    "harmony" => weights::REFINED_HARMONY_PREFIX,
                    _ => return Err("unknown frame head".into()),
                };
                let result =
                    frame_head::run_namespaced(namespace, first, &weights, states, threads)?;
                let mut out = io::BufWriter::with_capacity(64 * 1024, io::stdout().lock());
                for value in result {
                    out.write_all(&value.to_le_bytes())?;
                }
                out.flush()?;
                return Ok(());
            }
            "genres-wav" => {
                return genres_wav(
                    Path::new(first),
                    Path::new(second),
                    Path::new(third),
                    positive_threads(threads)?,
                );
            }
            "encoder-wav-f32" => {
                let layers = third
                    .split(',')
                    .map(str::parse)
                    .collect::<Result<Vec<usize>, _>>()?;
                let wave = encoder::load_wav(Path::new(second))?;
                let states = encoder::encode_file(
                    Path::new(first),
                    &wave,
                    &layers,
                    positive_threads(threads)?,
                )?;
                let mut out = io::BufWriter::with_capacity(64 * 1024, io::stdout().lock());
                for value in states.into_iter().flatten() {
                    out.write_all(&value.to_le_bytes())?;
                }
                out.flush()?;
                return Ok(());
            }
            _ => {}
        }
    }
    let [command, model, features, threads, runs] = args.as_slice() else {
        return Err("usage: tsumugi-ggml <genres-features|chords-queries|chords-queries-f32> MODEL_BUNDLE INPUT.safetensors THREADS RUNS\n       tsumugi-ggml genres-wav TSUMUGI-GENRES.GGUF SHEETSAGE2-REFINED.GGUF AUDIO.wav THREADS\n       tsumugi-ggml chords-wav TSUMUGI-CHORDS.GGUF SHEETSAGE2-REFINED.GGUF AUDIO.wav THREADS\n       tsumugi-ggml bundle-info FILE.gguf\n       tsumugi-ggml encoder-wav-f32 SHEETSAGE2-REFINED.GGUF AUDIO.wav LAYERS THREADS".into());
    };
    let threads = positive_threads(threads)?;
    let runs = runs.parse::<usize>()?;
    let folder = Path::new(model);
    let feature_bytes = fs::read(features)?;
    let features = SafeTensors::deserialize(&feature_bytes)?;
    match command.as_str() {
        "genres-features" => {
            let (config, weight_bytes) = load_genres_parts(folder)?;
            let weights = weights::Weights::parse(&weight_bytes)?;
            print_genres(
                &config,
                &weights,
                load_view(&features, "features")?,
                threads,
                runs,
            )?;
        }
        "chord-features-f32" | "chord-stem-f32" | "chord-model-f32" => {
            let wave = load_view(&features, "wave")?;
            let values = if command == "chord-model-f32" {
                let bytes = load_chords_weights(folder)?;
                let weights = weights::Weights::parse(&bytes)?;
                chord_song::evaluate(
                    &weights,
                    wave,
                    load_view(&features, "beat")?,
                    load_view(&features, "key")?,
                    threads,
                )?
            } else {
                let (batch, frames, spec) = chord_front::features(wave)?;
                if command == "chord-stem-f32" {
                    let bytes = load_chords_weights(folder)?;
                    let weights = weights::Weights::parse(&bytes)?;
                    let spec: Vec<_> = spec.into_iter().flat_map(f32::to_le_bytes).collect();
                    chord_front::stem(&weights, batch, frames, &spec, threads)?
                } else {
                    spec
                }
            };
            let mut out = io::BufWriter::with_capacity(64 * 1024, io::stdout().lock());
            for value in values {
                out.write_all(&value.to_le_bytes())?;
            }
            out.flush()?;
        }
        "chords-tokens-f32" => {
            let bytes = load_chords_weights(folder)?;
            let weights = weights::Weights::parse(&bytes)?;
            let queries = chord_stack::run(&weights, load_view(&features, "tokens")?, threads)?;
            let mut out = io::BufWriter::with_capacity(64 * 1024, io::stdout().lock());
            for query in queries {
                out.write_all(&query.to_le_bytes())?;
            }
            out.flush()?;
        }
        "chords-queries" | "chords-queries-f32" => {
            let bytes = load_chords_weights(folder)?;
            let weights = weights::Weights::parse(&bytes)?;
            let mut graph =
                chords::Readout::new(&weights, load_view(&features, "queries")?, threads)?;
            let timings_ms = measure(runs, || graph.compute())?;
            let logits = graph.logits();
            if logits.iter().any(|x| !x.is_finite()) {
                return Err("the chord graph returned nonfinite logits".into());
            }
            if command == "chords-queries-f32" {
                let mut out = io::BufWriter::with_capacity(64 * 1024, io::stdout().lock());
                for logit in logits {
                    out.write_all(&logit.to_le_bytes())?;
                }
                out.flush()?;
                return Ok(());
            }
            let logits: Vec<&[f32]> = logits
                .as_chunks::<{ chords::CLASSES }>()
                .0
                .iter()
                .map(|row| row.as_slice())
                .collect();
            println!(
                "{}",
                serde_json::json!({"logits": logits, "timings_ms": timings_ms})
            );
        }
        _ => return Err(format!("unknown command: {command}").into()),
    }
    Ok(())
}

fn measure<E>(runs: usize, mut inference: impl FnMut() -> Result<(), E>) -> Result<Vec<f64>, E> {
    inference()?;
    let mut timings_ms = Vec::with_capacity(runs);
    for _ in 0..runs {
        let start = Instant::now();
        inference()?;
        timings_ms.push(start.elapsed().as_secs_f64() * 1000.0);
    }
    Ok(timings_ms)
}

/// Converts a tensor from a SafeTensors file into the crate-internal view.
/// SafeTensors I/O stays at this CLI boundary; everything downstream uses
/// `weights::TensorView`.
fn load_view<'a>(
    tensors: &SafeTensors<'a>,
    name: &str,
) -> Result<weights::TensorView<'a>, Box<dyn Error>> {
    let view = tensors.tensor(name)?;
    let dtype = match view.dtype() {
        safetensors::Dtype::F32 => weights::Dtype::F32,
        safetensors::Dtype::F16 => weights::Dtype::F16,
        other => return Err(format!("unsupported dtype {other:?} for {name}").into()),
    };
    weights::TensorView::new(dtype, view.shape().to_vec(), view.data())
}

fn positive_threads(value: &str) -> Result<i32, Box<dyn Error>> {
    let n = value.parse::<i32>()?;
    if n < 1 {
        return Err("THREADS must be positive".into());
    }
    Ok(n)
}

/// Prints the bundle kind, format version, upstream provenance and embedded
/// payload sizes for a GGUF file. Non-bundle GGUF files report a
/// null bundle kind. Also reports `general.architecture` (base architecture,
/// e.g. `sheetsage2`) and `general.name` (fine-tune identity, e.g.
/// `SheetSage2-Refined`).
fn bundle_info(path: &Path) -> Result<(), Box<dyn Error>> {
    let file = fs::File::open(path)?;
    // SAFETY: the file is read-only for the duration of this call.
    let map = unsafe { memmap2::Mmap::map(&file)? };
    let weights = weights::Weights::parse(&map)?;
    let (repo, revision, commit) = weights.bundle_source();
    let heads: Option<serde_json::Value> = weights
        .bundle_heads()
        .and_then(|text| serde_json::from_str(&text).ok());
    println!(
        "{}",
        serde_json::json!({
            "path": path,
            "bundle": weights.bundle_kind(),
            "format_version": weights.bundle_format_version(),
            "general_architecture": weights.general_architecture(),
            "general_name": weights.general_name(),
            "source_repo": repo,
            "source_revision": revision,
            "source_commit": commit,
            "has_config": weights.bundle_config().is_ok(),
            "has_decoder": weights.bundle_decoder().is_ok(),
            "sheetsage2_heads": heads,
            "tensors": weights.tensor_count(),
        })
    );
    Ok(())
}

/// Loads a `tsumugi-genres.gguf` bundle. The returned bytes outlive the
/// parsed config and weights.
fn load_genres_parts(path: &Path) -> Result<(Config, Vec<u8>), Box<dyn Error>> {
    let bytes = fs::read(path)?;
    let weights = weights::Weights::parse(&bytes)?;
    weights.check_bundle("tsumugi-genres")?;
    let config: Config = serde_json::from_str(&weights.bundle_config()?)?;
    Ok((config, bytes))
}

/// Loads a `tsumugi-chords.gguf` bundle.
fn load_chords_weights(path: &Path) -> Result<Vec<u8>, Box<dyn Error>> {
    let bytes = fs::read(path)?;
    let weights = weights::Weights::parse(&bytes)?;
    weights.check_bundle("tsumugi-chords")?;
    Ok(bytes)
}

fn genres_wav(
    folder: &Path,
    encoder: &Path,
    audio: &Path,
    threads: i32,
) -> Result<(), Box<dyn Error>> {
    let (config, bytes) = load_genres_parts(folder)?;
    let weights = weights::Weights::parse(&bytes)?;
    let audio = encoder::load_wav(audio)?;
    if std::env::var("TSUMUGI_GGML_DEVICE").is_ok_and(|name| name.starts_with("Vulkan"))
        && (encoder::RATE..=encoder::WINDOW).contains(&audio.len())
    {
        let mut graph = GenreGraph::from_window(&config, &weights, encoder, &audio, threads)?;
        graph.compute()?;
        return genre_json(&config, graph.scores(), vec![]);
    }
    let states = encoder::encode_file(encoder, &audio, &config.layers, threads)?;
    let seconds = (states[0].len() / encoder::WIDTH).div_ceil(25);
    let mut data = Vec::with_capacity(states.len() * seconds * encoder::WIDTH * 4);
    for layer in &states {
        for second in layer.chunks(25 * encoder::WIDTH) {
            let frames = second.len() / encoder::WIDTH;
            for channel in 0..encoder::WIDTH {
                let sum: f32 = second
                    .as_chunks::<{ encoder::WIDTH }>()
                    .0
                    .iter()
                    .map(|row| row[channel])
                    .sum();
                let mean = half::f16::from_f32(sum / frames as f32).to_f32();
                data.extend(mean.to_le_bytes());
            }
        }
    }
    let features = weights::TensorView::new(
        weights::Dtype::F32,
        vec![states.len(), seconds, encoder::WIDTH],
        &data,
    )?;
    print_genres(&config, &weights, features, threads, 0)
}

fn print_genres(
    config: &Config,
    weights: &weights::Weights<'_>,
    features: weights::TensorView<'_>,
    threads: i32,
    runs: usize,
) -> Result<(), Box<dyn Error>> {
    let mut graph = GenreGraph::new(config, weights, features, threads)?;
    let timings_ms = measure(runs, || graph.compute())?;
    genre_json(config, graph.scores(), timings_ms)
}

fn genre_json(
    config: &Config,
    scores: Vec<f32>,
    timings_ms: Vec<f64>,
) -> Result<(), Box<dyn Error>> {
    let mut scores: Vec<_> = config.genres.iter().zip(scores).collect();
    if scores.iter().any(|(_, score)| !score.is_finite()) {
        return Err("the genre graph returned a nonfinite probability".into());
    }
    scores.sort_by(|(_, a), (_, b)| b.total_cmp(a));
    let genres: Vec<_> = scores.into_iter().map(|(genre, score)| {
        serde_json::json!({"id": genre.id, "name": genre.name, "score": score})
    }).collect();
    println!(
        "{}",
        serde_json::json!({"genres": genres, "timings_ms": timings_ms})
    );
    Ok(())
}
