# Dataset card: hurdy-gurdy, CC0 museum photos

The set has 22 training images and 2 held-out test images: photos of 5 real hurdy-gurdies, all from museum open-access APIs. The goal is to teach FLUX 3 Image Klein Base the instrument type: crank, wheel, keybox with keys, and a pear- or lute-shaped body. The base model draws none of these (`assets/baseline.jpg`: crank, wheel and keybox together in 0 of 32 images).

![8 training images with their captions](dataset_examples.jpg)

## Sources and licence

I downloaded every image through the official object endpoints. Scraping was not used (`scripts/fetch_museum.py`).

| Museum | API endpoint | Licence field as returned |
|---|---|---|
| Cleveland Museum of Art | `https://openaccess-api.clevelandart.org/api/artworks/<id>` | `share_license_status = CC0` |
| The Metropolitan Museum of Art | `https://collectionapi.metmuseum.org/public/collection/v1/objects/<id>` | `isPublicDomain = True` |

Cleveland files are the API's `images.print` JPEGs (3400 px long side). Met files are `primaryImage` plus `additionalImages`. `data/manifest.csv` has one row per downloaded image. Each row gives museum, object id, accession number, title, date, culture, image URL, object URL, licence field and value, download date, the sha256 of the source and processed file, crop box, bucket and caption. CC0 does not require credit; both museums are credited in the README anyway.

## Instruments

| Accession | Museum | Title, date, culture | Downloaded | Train | Hold-out | Note |
|---|---|---|---|---|---|---|
| 2020.422 | CMA | Vielle à Roue (Hurdy-Gurdy), 1865–70, France | 12 | 8 | 0 | balanced, 4 near-identical views dropped |
| 1918.378 | CMA | Vielle à roue, 1700s, France | 7 | 6 | 0 | 1 dropped, painted accession number on body |
| 1918.354 | CMA | Vielle à roue, 1700s, France | 7 | 6 | 0 | 1 dropped, painted accession number on body |
| 89.4.1059 | Met | Hurdy-Gurdy, second half 18th century, French | 2 | 2 | 0 | 1 colour, 1 black-and-white |
| **1983.487.1** | Met | Hurdy-Gurdy, ca. 1879, French | 2 | 0 | **2** | **held out**, both black-and-white |
| 89.4.1058 | Met | Hurdy-Gurdy, 19th century, German? | 1 | 0 | 0 | dropped, 431×194 px |
| 89.4.1055 | Met | Hurdy-Gurdy, 1794, German? | 1 | 0 | 0 | dropped, 476×184 px |
| | | | **32** | **22** | **2** | 8 dropped |

All 5 instruments that remain are French, from the 1700s to 1879.

## Cleaning rules (`scripts/preprocess_museum.py`, log in `data/processed/prep_log.csv`)

1. Resolution: short side under 1024 px → drop (2 images).
2. Labels, charts, rulers, mounts. I checked every photo by eye and ran a scan for saturated-red pixel clusters. There were no charts, rulers or mounts. Four Cleveland photos carry a painted red accession number:
   - two crop out cleanly (`cma_1918-354_03` keeps x 25–100 %, `cma_1918-378_03` keeps x 28–100 %);
   - two have the number on the body itself and are dropped (`cma_1918-354_06`, `cma_1918-378_06`).

   Maker's paper labels inside open keybox lids are part of the instrument and stay.
3. Hold-out: all photos of Met 1983.487.1 go to `data/processed/holdout/`.
4. Balance: at most 8 per instrument. 2020.422 had four pairs of near-identical camera angles; I dropped one of each pair (`_01`, `_04`, `_06`, `_10`).
5. Metadata: EXIF orientation applied, then re-encoded from raw pixels. No EXIF, ICC or XMP remains.
6. Near-duplicates: pHash (64 bit), threshold Hamming distance ≤ 6. None found; the closest kept pair is at 10. pHash does not separate camera angles on these plain backdrops, so step 4 was done by eye.
7. Aspect buckets: centre-crop to the nearest of 1:1, 4:3, 3:4, 3:2, 2:3, 16:9, 9:16, 2:1, 1:2 (0–10 % trimmed), then resize to a short side of 1024 px.

Contact sheet of all 22 training images after cropping: `data/processed/contact_sheet_train.jpg`.

## Captions (`scripts/caption.py`, QA in `data/caption_qa.md`)

- Model: Qwen3-VL-4B-Instruct, the text encoder shipped in `black-forest-labs/flux-3-image-klein-base` at commit `617a460237d5`. Greedy decoding. Unloaded after captioning.
- Format: `mzgurdy hurdy-gurdy, <view>, <wood colours and decoration>, [black-and-white photograph,] <lighting>, <backdrop>`.
- Backdrop phrase, set by a pixel rule on the image border (`backdrop()` in `scripts/caption.py`): "plain light grey studio background" (18), "grey studio background fading to black at the top" (4, front and back views of the 1918 instruments), "plain white studio background" (2, Met 89.4.1059). Naming the backdrop accurately ties it to these words rather than to the trigger, so prompts without them can move the instrument into other scenes.
- The VLM answers three separate questions (view, decoration, lighting). Each question forbids naming parts. Any answer with a mechanism word gets one retry, then that phrase is removed.
- The four close-ups get hand-set view phrases, because the VLM cannot name the parts: "close-up of the keybox from the side" (`1918-354_02`, `1918-378_02`) and "close-up of the wheel cover at an angle" (`1918-354_03`, `1918-378_03`).
- The mechanism itself is never described. That is what the LoRA should learn.
- QA result: 24 captions, 0 empty, 0 duplicates, 0 missing the trigger, 0 missing a backdrop phrase, 0 mechanism words outside the hand-set phrases, length 25–33 words, 0 outliers.

## Known issues

- 3 of 24 images are black-and-white: 1 in training (`met_89-4-1059_01`, captioned "black-and-white photograph" so the trigger does not take on the missing colour), and both hold-out photos. The hold-out similarity metric compares greyscale versions of generated and reference images.
- The VLM decoration phrases are mostly right but not checked word by word. Examples: "painted figures" on `2020-422_00` refers to the painted scene on the keybox; "golden feet" on `1918-378_01` describes the small turned feet.
- Five instruments is a narrow sample: all French, all museum pieces, all on studio backdrops.
