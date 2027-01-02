// Reads "path.f32" (16 kHz mono float32 little-endian) lines from stdin, prints "path\ttext\tdecode_seconds".
use std::io::BufRead;
use std::time::Instant;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (asr, vad, threads, lang) = (&a[1], &a[2], a[3].parse::<usize>().unwrap(), &a[4]);
    let mut m = tinyasr::Models::load_file(asr, vad).expect("load");
    m.set_threads(threads);
    for line in std::io::stdin().lock().lines() {
        let p = line.unwrap();
        let bytes = std::fs::read(&p).unwrap();
        let pcm: Vec<f32> = bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        let t = Instant::now();
        let mut tr = tinyasr::Transcription::new(&m, lang, tinyasr::DEFAULT_BEAM).expect("session");
        tr.push(&pcm);
        tr.finish();
        let mut text = String::new();
        for words in &mut tr {
            for w in words {
                if !w.join && !text.is_empty() { text.push(' '); }
                text.push_str(&w.text);
            }
        }
        println!("{}\t{}\t{:.4}", p, text.replace('\t', " ").replace('\n', " "), t.elapsed().as_secs_f64());
    }
}
