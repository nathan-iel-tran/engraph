//! Batched query embedding must match single-query embedding.
//!
//! `#[ignore]`: needs the embeddinggemma GGUF under `~/.engraph/models`
//! (downloaded on first use).

use engraph::config::Config;
use engraph::llm::{LlamaEmbed, SharedEmbedModel};

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    dot / (na * nb)
}

#[test]
#[ignore]
fn test_embed_queries_matches_embed_one() {
    let models_dir = Config::data_dir().unwrap().join("models");
    let model = LlamaEmbed::new(&models_dir, &Config::default()).unwrap();

    let variants = [
        "rust",
        "how do I configure the file watcher debounce interval",
        "notes about quarterly planning meetings with the platform team last month",
        "wikilink graph expansion",
        "what did we decide about the sqlite vector index migration and why was the dimension changed",
    ];

    let batched = SharedEmbedModel::embed_queries(&model, &variants).unwrap();
    assert_eq!(batched.len(), variants.len());

    for (i, variant) in variants.iter().enumerate() {
        let single = SharedEmbedModel::embed_one(&model, variant).unwrap();
        assert_eq!(batched[i].len(), single.len());
        let cos = cosine(&batched[i], &single);
        println!("variant {i} ({} chars): cosine {cos:.6}", variant.len());
        assert!(cos >= 0.999, "variant {i} cosine {cos} < 0.999");
    }

    let cross = cosine(&batched[0], &batched[2]);
    println!("cross-variant cosine (0 vs 2, must differ from 1): {cross:.6}");
    assert!(cross < 0.999);
}
