# Querying a lens caption dataset

The `lens` schema holds photos and the captions argus-lens wrote for them. Read this before writing SQL.

## Tables

| Table | One row per | Key |
|---|---|---|
| `lens.asset` | photo | `sha256` |
| `lens.caption` | caption of a photo | `(asset_sha256, version)` |
| `lens.caption_variant` | named rewrite of a caption | `(asset_sha256, version, variant)` |
| `lens.caption_fragment` | piece of a caption, in a category bucket | `(asset_sha256, version, source, category, position)` |
| `lens.caption_embedding` | embedding of a caption's final text | `(asset_sha256, version, model)` |
| `lens.caption_change` | caption write or delete, in commit order | `seq` |

Every table but `asset` joins to `caption` on `(asset_sha256, version)`, and to `asset` on
`asset_sha256 = asset.sha256`. People refer to a photo by `asset.name`, which is unique.

## A photo can have several captions

`caption.version` numbers the captions of one photo from 1. The **first** caption is version 1 and the **latest**
is the highest version that photo has. Most questions are about one of them, so filter on `version`: a query
that does not will count a re-captioned photo more than once. Variants, fragments and embeddings carry the
same `version`.

```sql
-- each photo's latest caption
SELECT DISTINCT ON (asset_sha256) * FROM lens.caption ORDER BY asset_sha256, version DESC;
```

## Fragments and buckets

lens captions an image twice, with a tagger and with a prose model, and sorts what each said into category
buckets. `lens.caption_fragment` holds the result:

- `source` is `tags` (one tag per row, lowercase, e.g. `dog`, `business suit`) or `prose` (one clause per row).
- `category` is the bucket: `identity`, `wardrobe`, `pose_composition`, `setting`, `lighting`, `action`, or
  `unclassified` for whatever fits none of them. Most tags are `unclassified`.

"Tagged X" means a row with `source = 'tags'` and `fragment = 'X'`, matched exactly. It does not mean the word
appears in `final_caption`, which is trimmed to a token budget and drops many tags. Count photos with
`count(DISTINCT asset_sha256)`, not rows: one caption has many fragments.

`caption.raw_tags` and `caption.raw_prose` are the two models' unprocessed output, before bucketing.

## Variants

Each caption has nine rows in `lens.caption_variant`: one per category (`identity`, `wardrobe`,
`pose_composition`, `setting`, `lighting`, `action`), plus `training`, `training_prose` and `zeroshot`.
`caption.selected_category` names the category variant that became `caption.final_caption`.

## Columns that need care

- `caption.subject_count` is the headcount: how many people the caption found. `NULL` means none was reported.
- `caption.metadata` is `jsonb`. Useful keys: `monochrome` (boolean), `subjects` (how the headcount was
  reached), `tag_reconcile` (`added`, `dropped`, `notes`: tags the reconciler changed), `empty_categories`.
- `caption.profile` is `jsonb`: `target_backend` (`sdxl`, `flux`), `target_category`, `target_style`.
- `caption.removed_phrases` and `caption.compaction_notes` are `jsonb` arrays of strings.
- `asset.camera` is the camera model and `asset.taken_at` the capture time, as ISO 8601 **text**
  (`2016-05-01T10:20:30`); both are `NULL` when the photo's EXIF had none. `asset.exif` is `jsonb` with the same
  facts plus `make`, `lens`, `iso`, `f_number`, `exposure_time`, `focal_length`, `software`, each present only
  when recorded. Location is never stored.

## Similarity

`lens.caption_embedding.embedding` is a pgvector `vector` of the caption's final text; `model` says which model
made it. Compare vectors of the same model with cosine distance (0 is identical).

pgvector lives in the `extensions` schema, which is not on a read-only connection's search path, so write the
operator in full:

```sql
SELECT a.embedding OPERATOR(extensions.<=>) b.embedding AS distance ...
```

A bare `<=>` fails with "operator does not exist". The function `lens.match_captions` belongs to the writing
API role and is not callable on a read-only connection, so compare the vectors in SQL as above.

## The change feed

`lens.caption_change` gets one row per caption write (`op = 'write'`) or delete (`op = 'delete'`); `seq`
follows commit order.
