use pyo3::prelude::*;
use pyo3::types::PyList;
use rand::seq::SliceRandom;
use rand::Rng;
use rayon::prelude::*;

// zestaw parametrów do augmentacji audio - losowanych per plik (zmiana głośności, częstotliwości i tempa, dodanie szumu)
#[derive(Debug, Clone)]
struct AugParams {
    volume: f32,
    noise_std: f32,
    pitch_rate: f32,
}

impl AugParams {
    fn random<R: Rng>(rng: &mut R) -> Self {
        AugParams {
            volume: rng.gen_range(0.6..1.4),
            noise_std: rng.gen_range(0.0..0.03),
            pitch_rate: rng.gen_range(0.8..1.25),
        }
    }
}

fn white_noise<R: Rng>(rng: &mut R, std: f32) -> f32 {
    if std == 0.0 {
        return 0.0;
    }
    let u1: f32 = rng.gen_range(f32::EPSILON..1.0);
    let u2: f32 = rng.gen::<f32>();
    let z = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos();
    z * std
}

// ratio > 1.0 = wyższy ton/szybciej, < 1.0 = niższy/wolniej
fn resample(samples: &[f32], ratio: f32) -> Vec<f32> {
    if (ratio - 1.0).abs() < 1e-4 {
        return samples.to_vec();
    }
    let new_len = ((samples.len() as f32) / ratio) as usize;
    (0..new_len)
        .map(|i| {
            let pos = i as f32 * ratio;
            let idx = pos as usize;
            let frac = pos - idx as f32;
            let a = samples.get(idx).copied().unwrap_or(0.0);
            let b = samples.get(idx + 1).copied().unwrap_or(0.0);
            a + frac * (b - a) // interpolacja liniowa - wylicz wartość nowej próbki, jako kombinacje próbek sąsiednich
        })
        .collect()
}

fn clip(x: f32) -> f32 {
    x.clamp(-1.0, 1.0)
}

fn augment_audio(samples: Vec<f32>, params: &AugParams) -> Vec<f32> {
    let mut rng = rand::thread_rng();

    // modyfikacja głośności
    let after_volume: Vec<f32> = samples.iter().map(|&s| clip(s * params.volume)).collect();
    // resample - zmiana tempa, częstotliwości
    let after_pitch = resample(&after_volume, params.pitch_rate);
    // dodanie szum
    let after_noise: Vec<f32> = after_pitch
        .iter()
        .map(|&s| clip(s + white_noise(&mut rng, params.noise_std)))
        .collect();

    after_noise
}

// funkcja eksportowana do Pythona przez PyO3
// przetwarza listę list f32 (1 el = próbki jednego pliku), zwraca listę list f32 po augmentacji
#[pyfunction]
fn augment_batch(py: Python<'_>, audio_list: Vec<Vec<f32>>) -> PyResult<PyObject> {
    let results: Vec<Vec<f32>> = audio_list
        .into_par_iter()
        .map(|samples| {
            let mut rng = rand::thread_rng();
            let params = AugParams::random(&mut rng);
            augment_audio(samples, &params)
        }) // równoległe przetwarzanie próbek audio z uzyciem Rayon
        .collect();

    let py_results = PyList::empty_bound(py);
    for track in results {
        let py_track = PyList::new_bound(py, track.iter());
        py_results.append(py_track)?;
    }

    Ok(py_results.into())
}

#[pymodule]
fn audio_augment(_py: Python<'_>, m: &PyModule) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(augment_batch, m)?)?;
    Ok(())
}
