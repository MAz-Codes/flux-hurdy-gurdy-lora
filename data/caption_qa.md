# Caption QA (hurdy-gurdy dataset)

Captioner: Qwen3-VL-4B-Instruct (black-forest-labs/flux-3-image-klein-base@617a460237d5/text_encoder), greedy

- Captions checked: 24 (22 train, 2 hold-out)
- Empty: 0
- Exact duplicates: 0
- Missing 'mzgurdy hurdy-gurdy' prefix: 0
- Missing backdrop phrase: 0
- Backdrop phrases (measured): 'grey studio background fading to black at the top' 4, 'plain light grey studio background' 18, 'plain white studio background' 2
- Mechanism or instrument words (regex `\b(crank\w*|wheels?|keys?|keybox\w*|keyboard|strings?|tangents?|hurdy|gurdy|vielle|tuning|pegs?|handle)\b`): 0 (hand-set close-up view phrases exempt)
- Length (words): min 25, median 29.5, max 33; outliers (outside 14.75-44.25 words, i.e. 0.5-1.5x median): 0

## Issues

None.

## All captions

| file | split | words | caption |
|---|---|---|---|
| cma_2020-422_00.jpg | train | 28 | mzgurdy hurdy-gurdy, side view of the whole object, brown, dark brown stripes, painted figures, floral motifs, decorative inlay patterns, soft even studio light, plain light grey studio background |
| cma_2020-422_02.jpg | train | 27 | mzgurdy hurdy-gurdy, overhead three-quarter view of the object, red, black, white, gold, and brown inlaid patterns and painted designs, even studio lighting, plain light grey studio background |
| cma_2020-422_03.jpg | train | 29 | mzgurdy hurdy-gurdy, three-quarter view from the side, angled slightly upward, brown, black, red, white, gold, and beige inlays and painted patterns, even studio lighting, plain light grey studio background |
| cma_2020-422_05.jpg | train | 30 | mzgurdy hurdy-gurdy, three-quarter view from the side, angled slightly upward, rich amber, deep black stripes, delicate floral inlay, and subtle carved details, even studio lighting, plain light grey studio background |
| cma_2020-422_07.jpg | train | 30 | mzgurdy hurdy-gurdy, side view, angled slightly upward, capturing full length, brown, black stripes, yellow with red floral, painted figures, inlaid geometric patterns, even studio lighting, plain light grey studio background |
| cma_2020-422_08.jpg | train | 28 | mzgurdy hurdy-gurdy, three-quarter view from the front, brown, black, and cream inlay with carved animal motifs and rope tassel, soft even studio light, plain light grey studio background |
| cma_2020-422_09.jpg | train | 28 | mzgurdy hurdy-gurdy, direct overhead view of the entire object, red, black, white, brown inlays, carved head, floral motifs, geometric patterns, even studio lighting, plain light grey studio background |
| cma_2020-422_11.jpg | train | 26 | mzgurdy hurdy-gurdy, direct rear view of the entire object, stripes of dark and light wood, carved head, tassel, even studio lighting, plain light grey studio background |
| cma_1918-378_00.jpg | train | 32 | mzgurdy hurdy-gurdy, front view of the entire object, red wood, black inlay, white floral patterns, carved head, decorative border, studio light from front, grey studio background fading to black at the top |
| cma_1918-378_01.jpg | train | 31 | mzgurdy hurdy-gurdy, front view of the whole object, stripes of dark and light wood, carved head, golden feet, studio light from front, grey studio background fading to black at the top |
| cma_1918-378_02.jpg | train | 28 | mzgurdy hurdy-gurdy, close-up of the keybox from the side, red, beige, black, white, and cream inlaid patterns on curved surface, even studio lighting, plain light grey studio background |
| cma_1918-378_03.jpg | train | 33 | mzgurdy hurdy-gurdy, close-up of the wheel cover at an angle, red carved head, black and white inlay, gold leaf, dark wood grain, light wood panel, even studio lighting, plain light grey studio background |
| cma_1918-378_04.jpg | train | 29 | mzgurdy hurdy-gurdy, side view of the whole object, rich red, dark brown, cream inlay, floral motifs, carved head, geometric patterns, soft even studio light, plain light grey studio background |
| cma_1918-378_05.jpg | train | 31 | mzgurdy hurdy-gurdy, side view of the whole object, red, brown, black, white, gold, and silver inlays, carved head, painted figures, decorative stripes, soft even studio light, plain light grey studio background |
| cma_1918-354_00.jpg | train | 31 | mzgurdy hurdy-gurdy, frontal view of the entire object, red, black, beige stripes, floral inlays, carved face, decorative patterns, studio light from front, grey studio background fading to black at the top |
| cma_1918-354_01.jpg | train | 32 | mzgurdy hurdy-gurdy, direct rear view of the entire object, dark and light wood stripes, carved head, worn surface finish, studio light from front, grey studio background fading to black at the top |
| cma_1918-354_02.jpg | train | 26 | mzgurdy hurdy-gurdy, close-up of the keybox from the side, yellow, red, black, white inlay patterns on curved surface, even studio lighting, plain light grey studio background |
| cma_1918-354_03.jpg | train | 30 | mzgurdy hurdy-gurdy, close-up of the wheel cover at an angle, brown, black, red, cream inlay patterns, floral motifs, carved decorative elements, even, diffused studio lighting, plain light grey studio background |
| cma_1918-354_04.jpg | train | 29 | mzgurdy hurdy-gurdy, side view of the whole object, brown stripes, carved head, painted figures, black inlay, faded yellow background, studio light from the left, plain light grey studio background |
| cma_1918-354_05.jpg | train | 28 | mzgurdy hurdy-gurdy, side view of the whole object, brown, red, black, white, and cream inlay patterns and painted stripes, soft even studio light, plain light grey studio background |
| met_1983-487-1_00.jpg | holdout | 30 | mzgurdy hurdy-gurdy, three-quarter view from the side, angled slightly upward, black, white, floral inlays, checkered patterns, scalloped borders, decorative stripes, black-and-white photograph, even studio lighting, plain light grey studio background |
| met_1983-487-1_01.jpg | holdout | 33 | mzgurdy hurdy-gurdy, three-quarter view from the side, angled slightly upward, inlaid floral motifs, checkered patterns, striped borders, scalloped edges, and carved decorative elements, black-and-white photograph, even studio lighting, plain light grey studio background |
| met_89-4-1059_00.jpg | train | 25 | mzgurdy hurdy-gurdy, three-quarter view from the side, brown wood, black and white stripes, carved head, inlaid patterns, soft even studio light, plain white studio background |
| met_89-4-1059_01.jpg | train | 31 | mzgurdy hurdy-gurdy, close-up side view of the object's upper section, carved head, bearded, beret, ornate collar, shell motif, striped pattern, inlaid details, black-and-white photograph, even studio lighting, plain white studio background |
