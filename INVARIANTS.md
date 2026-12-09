# INVARIANTS.md — argus-lens

What must never happen in argus-lens, each beside the check that enforces it: a failing test names its row here.
[CLAUDE.md](CLAUDE.md) keeps only what no check catches. Tests are `tests/<file>::<test>`; CI also runs them with CPU
torch (the `torch` job), and without the `server` extra most of these skip.

| Never | Enforced by |
|---|---|
| **Sidecars** | |
| A basename collision in a batch overwrites a caption (it must be a per-image error) | `test_folder_endpoints::test_caption_folder_reports_sidecar_stem_collision`, `test_manifest_endpoint::test_manifest_reports_sidecar_stem_collision`, `test_export_txt::test_names_sharing_a_sidecar_raise_and_write_nothing` |
| `caption_directory` re-captions an image that already has a `.txt` when `overwrite` is not set | `test_engine_core::test_directory_still_skips_existing_sidecars` |
| An XMP write drops foreign properties or clobbers an unparseable sidecar | `test_connectors::test_xmp_sink_merges_into_existing_sidecar`, `::test_xmp_sink_leaves_unreadable_sidecar_untouched` |
| Lens grows its own XMP writer or GPU coordinator (use `argus_cortex.xmp` / `argus_cortex.gpu`) | `test_shared_modules` (source scan) |
| **Wire schema** | |
| A `CaptionResult` field or `caption_variants` key is renamed or dropped (argus-studio and lightbox read them) | `test_wire_schema` |
| A `metadata.backends` key is renamed or dropped, or it records a base URL, an API key or custom prompt text | `test_wire_schema::test_metadata_backends_keys_are_stable`, `test_caption_provenance::test_metadata_never_carries_the_url_the_key_or_custom_prompt_text` |
| A manifest major other than 1.x/2.x is accepted | `test_manifest_endpoint::test_manifest_rejects_unsupported_major_version` |
| **Server safety** | |
| A folder, manifest or immich path escapes the source root (absolute, `..` or symlink) | `test_folder_endpoints::test_caption_folder_rejects_path_outside_root`, `test_manifest_endpoint::test_manifest_symlink_out_of_the_root_is_refused` |
| `/caption/url` connects to an internal address | `test_caption_url_endpoint::test_internal_url_is_400_without_connecting` |
| `/v1` fetches an `http(s)` image URL | `test_openai_router::test_remote_image_url_is_refused_without_fetching` |
| A cross-site write passes, or `*` grants credentials or writes | `test_write_guard::test_wildcard_reads_anywhere_but_never_writes_cross_site`, `::test_cross_site_write_refused_even_with_cors_off` |
| `/admin/unload` runs without the token when `ARGUS_ADMIN_TOKEN` is set, or leaves a pooled engine loaded | `test_meta_endpoints::test_admin_unload_requires_token_when_configured`, `test_backend_selection::test_admin_unload_frees_switched_engines_too` |
| `/admin/unload` runs with `ARGUS_ADMIN_TOKEN` unset, on any bind address or behind any proxy (ADR 0019) | `test_meta_endpoints::test_admin_unload_is_closed_without_a_token_from_any_caller`, `test_cli_io::test_serve_closes_admin_unload_without_a_token_on_every_bind_address` |
| A route that is not a read (any `POST` but `/admin/unload`) runs without `ARGUS_LENS_API_TOKEN` (or its alias `LENS_API_TOKEN`): with it unset on a server not bound to loopback, or with a missing or wrong token once it is set (ADR 0020) | `test_api_token::test_every_write_route_is_closed_without_a_token_off_loopback`, `::test_every_write_route_needs_the_token_once_it_is_set`, `::test_serve_opens_the_caption_endpoints_without_a_token_only_on_loopback`, `::test_the_old_name_lens_api_token_still_works` |
| The Immich API key is sent on a cross-origin redirect | `test_immich_connector::test_fetch_original_drops_api_key_on_cross_origin_redirect` |
| A CSV export cell starts a formula | `test_export_file::test_csv_escapes_formula_triggers` |
| Model-repo Python runs without `HF_TRUST_REMOTE_CODE` | `test_remote_code` (every loader, plus a source scan for a hardcoded `trust_remote_code=True`), `test_florence2_backend::test_remote_code_is_off_by_default` |
| **Backends** | |
| A bad per-request `backend` falls back to the default, or fails after streaming starts (it must be a 400 first) | `test_backend_selection::test_unknown_backend_is_a_400`, `::test_stream_refuses_a_bad_backend_before_streaming` |
| Replay re-runs assembly, or falls back to a live model on a miss (`ReplayMiss`) | `test_replay_backend::test_lookup_by_sha256_returns_recorded_result_verbatim`, `::test_engine_raises_replay_miss_for_unknown_asset` |
| Lineage records without `LENS_RECORD_LINEAGE=1`, records a replay, fails a caption on a store error, or records `/v1` captions | `test_lineage::test_recorder_from_env_is_opt_in`, `::test_replay_never_records`, `::test_a_failed_write_never_fails_the_caption`, `::test_server_records_captions_but_not_the_v1_router` |
| A failed text read (OCR down, a bad answer) drops a text claim, or skips the check silently (it falls back to the next reader, else counts an error) | `test_reconcile_ocr::test_ocr_failure_raises_and_never_drops_a_claim`, `::test_routing_falls_back_and_records_which_reader_decided`, `::test_routing_with_every_reader_down_is_an_error_not_a_skip` |
| A text claim nothing of which was read is dropped (only a contradicting transcription drops one) | `test_reconcile_ocr::test_tape_claims_drop_only_on_evidence`, `::test_unread_claim_survives_a_partial_transcript` |
| Lens imports argus-retina or an OCR engine (text is read over HTTP via `argus_cortex.moderation.OcrClient`) | `test_shared_modules::test_no_in_process_ocr_engine_or_retina_import` (retina and OCR engines); `.importlinter` contract `no-sibling-argus-packages` (retina, with every other sibling package except cortex) |
| A failed pose read (puppet down, busy past its retries, an error status, a wrong wire major) drops or rewrites a posture word, or falls back to another verifier | `test_reconcile_pose::test_a_failed_pose_read_never_drops_or_rewrites_a_posture_word`, `::test_an_unreadable_answer_raises`, `::test_client_gives_up_on_a_puppet_that_stays_busy` |
| The pose check adds a posture word, or corrects a tag dispute without the tags and the measured stance agreeing | `test_reconcile_pose::test_posture_words_are_never_added`, `::test_judge_a_tag_dispute`, `::test_judge_a_posture_claim` |
| Lens imports argus-puppet or a pose estimator (pose is read over HTTP from `LENS_POSE_URL`, else the suite-wide `ARGUS_PUPPET_URL`) | `test_reconcile_pose::test_lens_never_imports_argus_puppet` (puppet and pose estimators); `.importlinter` contract `no-sibling-argus-packages` (puppet, with every other sibling package except cortex) |
| A pose image is sent anywhere but the configured puppet (`LENS_POSE_URL`, else `ARGUS_PUPPET_URL`): another host, a redirect target, a URL from a request | `test_reconcile_pose::test_a_pose_image_goes_nowhere_but_lens_pose_url`, `::test_a_redirect_is_not_followed`, `::test_the_allow_list_is_the_configured_host_alone`, `::test_pose_verifier_needs_the_env_url` |
| A malformed OCR or puppet URL reads as "not configured" (it raises `PeerRefused`, naming the variable) | `test_reconcile_pose::test_a_malformed_puppet_url_is_refused_not_read_as_unset`, `test_reconcile_ocr::test_a_malformed_ocr_url_is_refused_not_read_as_unset` |
| `/health` drops a field clients read, stops validating as cortex's `ServiceHealth` and `ResidentHealth`, or answers anything but 200 (argus-iris raises on it) | `test_meta_endpoints::test_health_is_service_health_and_keeps_every_earlier_field`, `::test_health_answers_200_whatever_the_model_state`, `::test_health_and_unload_follow_the_resident_contract` |
| A sibling call (pose, OCR, VQA) runs while lens holds the caption's GPU lease, or a local GPU verifier (Molmo, Florence on CUDA) runs its model unleased | `test_reconcile_lease::test_a_sibling_call_runs_with_no_lease_held`, `::test_a_local_gpu_verifier_leases_with_the_captions_kind` |
| A reconcile verifier (Molmo, Florence) downloads its weights while holding the GPU lease (#191) | `test_reconcile_lease::test_molmo_downloads_its_weights_with_no_lease_held`, `::test_florence_downloads_its_weights_with_no_lease_held` |
| A GPU lease names a `kind` that `gpu-tenant.yaml` doesn't declare | `test_gpu_tenant::test_manifest_validates_and_declares_every_lease_kind`, `::test_manifest_declares_each_remote_model_kind_with_its_footprint` |
| A remote-model call (prose, refine, verify) leases while lens holds its caption lease, or a hybrid's remote prose runs under that lease (ADR 0017) | `test_remote_leases::test_hybrid_leases_its_tag_stage_then_the_remote_prose_separately`, `::test_a_vqa_verifier_leases_each_question_as_verify` |
| A remote-model call is leased for a cloud URL or one iris doesn't serve, through anything but the broker, or fails because iris can't be read | `test_remote_leases::test_a_cloud_or_unserved_url_is_not_leased`, `::test_no_broker_means_no_remote_lease`, `::test_iris_unreadable_means_unleased_not_failed`, `::test_remote_leases_mirror_the_broker_without_its_flock_fallback` |
| **RAM++ port** (`backends/_ram/`, vendored from upstream) | |
| A module or parameter name stops matching the upstream checkpoint | `test_ram_backend::test_ram_plus_matches_every_checkpoint_tensor` against `tests/fixtures/ram_plus_checkpoint_layout.json` (every tensor's name and shape, recorded from the real file; regenerate it only from the real checkpoint) |
| `_ram/vocab.py` or `_ram/packs.py` imports torch | `test_ram_backend` and `test_ram_vocab_packs` import them at module level, so collection fails in torch-free CI |
| A vocabulary pack's embeddings aren't 51 × 512 per tag (CLIP ViT-B/16) | `test_ram_vocab_packs` (manifest checks, and `::test_build_pack_and_apply_it_to_a_model` for the tensor), `test_ram_backend::test_bundled_vocabulary_matches_the_checkpoint_label_embed` |
