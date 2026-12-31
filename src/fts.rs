// FTS5 search support.
//
// The `FtsResult` struct and `fts_search` method live on `Store` (in store.rs)
// since the store owns the database connection. We re-export `FtsResult` here
// so downstream code can import it from either location.

pub use crate::store::FtsResult;

#[cfg(test)]
mod tests {
    use crate::docid::generate_docid;
    use crate::store::Store;

    fn setup_store() -> Store {
        let store = Store::open_memory().unwrap();
        store.ensure_fts_table().unwrap();
        store
    }

    #[test]
    fn test_fts_exact_match() {
        let store = setup_store();
        let file_id = store
            .insert_file(
                "notes/ticket.md",
                "hash1",
                100,
                &[],
                &generate_docid("notes/ticket.md"),
                None,
                None,
            )
            .unwrap();

        store
            .insert_fts_chunk(file_id, 0, "BRE-2579 delivery date extension for checkout")
            .unwrap();

        let results = store.fts_search("BRE-2579", 10).unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].file_id, file_id);
        assert_eq!(results[0].chunk_seq, 0);
        assert!(
            results[0].score > 0.0,
            "score should be positive (negated BM25)"
        );
    }

    #[test]
    fn test_fts_no_match() {
        let store = setup_store();
        let file_id = store
            .insert_file(
                "notes/note.md",
                "hash1",
                100,
                &[],
                &generate_docid("notes/note.md"),
                None,
                None,
            )
            .unwrap();

        store
            .insert_fts_chunk(file_id, 0, "Rust programming language guide")
            .unwrap();

        let results = store.fts_search("kubernetes", 10).unwrap();
        assert_eq!(results.len(), 0);
    }

    #[test]
    fn test_fts_multiple_results() {
        let store = setup_store();

        let file_id1 = store
            .insert_file(
                "notes/a.md",
                "h1",
                100,
                &[],
                &generate_docid("notes/a.md"),
                None,
                None,
            )
            .unwrap();
        let file_id2 = store
            .insert_file(
                "notes/b.md",
                "h2",
                100,
                &[],
                &generate_docid("notes/b.md"),
                None,
                None,
            )
            .unwrap();
        let file_id3 = store
            .insert_file(
                "notes/c.md",
                "h3",
                100,
                &[],
                &generate_docid("notes/c.md"),
                None,
                None,
            )
            .unwrap();

        // Chunk with "delivery" appearing multiple times should rank higher.
        store
            .insert_fts_chunk(
                file_id1,
                0,
                "delivery date delivery schedule delivery tracking",
            )
            .unwrap();
        store
            .insert_fts_chunk(file_id2, 0, "delivery date for the checkout page")
            .unwrap();
        store
            .insert_fts_chunk(file_id3, 0, "unrelated content about Rust and WebAssembly")
            .unwrap();

        let results = store.fts_search("delivery", 10).unwrap();
        assert_eq!(results.len(), 2, "only 2 chunks mention 'delivery'");

        // Results should be sorted by score descending.
        assert!(
            results[0].score >= results[1].score,
            "results should be ranked by relevance"
        );
    }

    #[test]
    fn test_fts_delete_chunks_for_file() {
        let store = setup_store();
        let file_id = store
            .insert_file(
                "notes/del.md",
                "hash1",
                100,
                &[],
                &generate_docid("notes/del.md"),
                None,
                None,
            )
            .unwrap();

        store
            .insert_fts_chunk(file_id, 0, "first chunk content")
            .unwrap();
        store
            .insert_fts_chunk(file_id, 1, "second chunk content")
            .unwrap();

        // Verify they exist.
        let results = store.fts_search("chunk", 10).unwrap();
        assert_eq!(results.len(), 2);

        // Delete and verify gone.
        store.delete_fts_chunks_for_file(file_id).unwrap();
        let results = store.fts_search("chunk", 10).unwrap();
        assert_eq!(results.len(), 0);
    }

    fn add_chunk(store: &Store, path: &str, text: &str) -> i64 {
        let file_id = store
            .insert_file(path, "h", 100, &[], &generate_docid(path), None, None)
            .unwrap();
        store.insert_fts_chunk(file_id, 0, text).unwrap();
        file_id
    }

    #[test]
    fn test_fts_any_finds_note_with_words_spread_through_it() {
        let store = setup_store();
        let ferry = add_chunk(
            &store,
            "notes/ferry.md",
            "The harbour opens early. Later, the ferry leaves from pier two. A timetable is pinned by the gate.",
        );
        add_chunk(&store, "notes/other.md", "Gardening tips for tomatoes");

        let question = "where can I find the harbour ferry timetable";
        assert!(store.fts_search(question, 10).unwrap().is_empty());

        let results = store.fts_search_any(question, 10).unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].file_id, ferry);
        assert!(results[0].score > 0.0);
    }

    #[test]
    fn test_fts_any_ranks_more_matching_words_first() {
        let store = setup_store();
        let few = add_chunk(&store, "notes/few.md", "ferry");
        let many = add_chunk(
            &store,
            "notes/many.md",
            "harbour ferry timetable for the lighthouse tour",
        );

        let results = store
            .fts_search_any("harbour ferry timetable lighthouse", 10)
            .unwrap();
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].file_id, many);
        assert_eq!(results[1].file_id, few);
    }

    #[test]
    fn test_fts_any_hyphenated_ticket_id_still_matches() {
        let store = setup_store();
        let id = add_chunk(&store, "notes/t.md", "ABC-4242 harbour ferry refund");
        add_chunk(&store, "notes/u.md", "ABC and 4242 appear apart");

        let results = store.fts_search_any("ABC-4242", 10).unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].file_id, id);

        let results = store.fts_search_any("status of ABC-4242?", 10).unwrap();
        assert_eq!(results[0].file_id, id);
    }

    #[test]
    fn test_fts_any_splits_words_on_punctuation_separators() {
        let store = setup_store();
        let ferry = add_chunk(&store, "notes/ferry.md", "ferry sails at noon");
        add_chunk(&store, "notes/other.md", "Gardening tips for tomatoes");

        for sep in [
            ",", ";", "/", "\\", "|", "(", ")", "[", "]", "{", "}", ", ", " / ", "\0",
        ] {
            let query = format!("harbour{sep}ferry");
            let results = store.fts_search_any(&query, 10).unwrap();
            assert_eq!(results.len(), 1, "separator {sep:?}");
            assert_eq!(results[0].file_id, ferry, "separator {sep:?}");
        }
    }

    #[test]
    fn test_fts_any_stop_word_only_question_matches() {
        let store = setup_store();
        let id = add_chunk(
            &store,
            "notes/a.md",
            "it is what it is at the end of the day",
        );
        add_chunk(&store, "notes/other.md", "Gardening tips for tomatoes");

        let results = store.fts_search_any("what is the", 10).unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].file_id, id);
    }

    #[test]
    fn test_fts_any_doubles_embedded_quotes() {
        let store = setup_store();
        let id = add_chunk(&store, "notes/q.md", "he said harbour closed early");
        let results = store.fts_search_any("said \"harbour", 10).unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].file_id, id);
    }

    #[test]
    fn test_fts_any_odd_queries_return_ok() {
        let store = setup_store();
        add_chunk(
            &store,
            "notes/a.md",
            "harbour ferry timetable and tide tables",
        );

        let odd = [
            "",
            "   ",
            "\t\n",
            "!!! ???",
            "-",
            "\"",
            "\"\"\"",
            "say \"harbour ferry",
            "\"harbour\" \"ferry\"",
            "AND",
            "OR NOT",
            "harbour AND ferry",
            "harbour NEAR ferry",
            "NEAR(harbour ferry, 2)",
            "harb*",
            "-harbour",
            "^harbour",
            "title:harbour",
            "(harbour",
            "harbour)",
            "日本語 テキスト 検索",
            "café über naïve",
            "emoji \u{1F6A2} ferry",
            "\0",
            "harbour\0ferry",
            "\0\"harbour",
        ];
        for q in odd {
            assert!(store.fts_search_any(q, 10).is_ok(), "query {:?} failed", q);
        }
        assert!(store.fts_search_any("", 10).unwrap().is_empty());
        assert!(store.fts_search_any("   ", 10).unwrap().is_empty());
        assert_eq!(
            store.fts_search_any("harbour AND ferry", 10).unwrap().len(),
            1
        );
        assert!(store.fts_search_any("\0", 10).unwrap().is_empty());
        assert_eq!(store.fts_search_any("harbour\0zzz", 10).unwrap().len(), 1);
    }
}
