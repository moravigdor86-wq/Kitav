# Hebrew handwriting datasets and evaluation plan

This document records candidate data sources for KITAV. It does **not** bundle any
external images, transcripts, model weights, contributor identifiers, or dataset
caches. Review the source terms before accessing, copying, or transforming data.

## Recommended first benchmark: ivrit.ai Hebrew Handwriting OCR Benchmark

Source: https://huggingface.co/datasets/ivrit-ai/hebrew-handwriting-ocr-benchmark

- 225 human-verified line crops across 10 pages / writers.
- The lines config provides an upright line image and gold text per row.
- The pages config provides whole pages plus line boxes and gold line text.
- The dataset card says each line has at least two independent volunteer
  transcriptions and disputed cases were adjudicated against the image.
- It is a **held-out test set**, not a training set.
- The files are access-gated: the user must sign in and accept the access terms.
  Review the ivrit.ai licence and Hugging Face access conditions before use.
- Rows contain writer demographics, consent metadata, submitter fingerprints,
  and volunteer user identifiers. KITAV must not store or emit those fields.
  Handwritten pages may contain incidental personal information.
- **Model-leakage guard:** the runner pins HeOCR 0.4.23 and its default measured
  `heocr-reader-handwriting v1.2` reader. Do not substitute
  `heocr-reader-handwriting-full v1.3` or a later full variant for this test:
  the upstream model card says that full v1.3 was trained on 206 of these 225
  benchmark lines and is explicitly unmeasured. Scoring that model here would
  leak test examples into training and would not be an independent benchmark.

Recommended use:
1. Start with the lines config to evaluate the recognizer on pre-cropped lines.
2. Use pages later to evaluate the whole-page segmentation + reading pipeline.
3. Keep all downloaded files and cache data local. Never commit them to the
   public KITAV repository or upload them to CI.
4. Report CER/WER, blank outputs, and failed reads. Keep the distinction between
   reference-crop line-recognition quality and full-page segmentation quality.
5. Do not train or tune on this held-out test set.

KITAV runner (requires the HeOCR isolated environment and the optional
Hugging Face datasets package):

~~~powershell
.venv-heocr\Scripts\python.exe -m pip install datasets
hf auth login
.venv-heocr\Scripts\python.exe -m kitav_engine.evaluation.run_hebrew_handwriting_benchmark --config lines --split test
~~~

For a short compatibility run, add --max-samples 10 --fast. The full run uses
all three reader width scales by default. --fast is not directly comparable to
the full reader configuration.

### Optional non-commercial reader comparison

HeOCR 0.4.23 also contains an explicit, opt-in loader for
heocr-reader-handwriting-nc v1.2, based on Mishkefet. It is **not** the default
reader and is licensed **CC-BY-NC-SA-4.0 (non-commercial use only)**. Do not use
this reader for commercial work. The weights are not included in the HeOCR wheel
or KITAV; no model download happens automatically.

In the isolated HeOCR environment, first download the five SHA-256-pinned files:

~~~powershell
.venv-heocr\Scripts\heocr.exe --download-model heocr-reader-handwriting-nc
~~~

Then run the same held-out benchmark with a separate output path:

~~~powershell
.venv-heocr\Scripts\python.exe -m kitav_engine.evaluation.run_hebrew_handwriting_benchmark --reader nc --config lines --split test --output results\hebrew_handwriting_benchmark\nc.json
~~~

For a paired A/B run on precisely the same dataset rows and in the same order,
use --reader both:

~~~powershell
.venv-heocr\Scripts\python.exe -m kitav_engine.evaluation.run_hebrew_handwriting_benchmark --reader both --config lines --split test --output results\hebrew_handwriting_benchmark\paired.json
~~~

The runner loads the dataset once, materializes its rows once, and sends those
same images, crops and references to both readers. It checks that the resulting
sample indexes match. The single JSON/HTML report compares each reader side by
side, includes CER/WER and word coverage with blank/error penalties, and counts
per-line wins/ties. It contains no transcripts or images. Both readers are loaded
before the gated dataset, so a missing NC model fails early without fetching the
dataset. Add --fast only for a compatibility smoke run; the NC reader then uses
one TTA view rather than three. Full A/B results should omit --fast.

The output JSON includes metrics, engine/model hashes, and sample positions only.
It does not include image data, gold text, OCR text, writer data, or volunteer
identifiers.

## Historical cursive scans: HASH

Source: https://github.com/HeOCR/hash

HASH indexes scanned handwritten Hebrew-script documents, including notes,
letters, notebooks, drafts, and forms from the 18th century onward. It is useful
for a later archival-document track, but its scan index is not itself a
human-verified OCR transcription benchmark.

- Repository-authored metadata is CC0.
- Scan rights are recorded per scan; check the individual entry and source
  evidence before downloading, transforming, training on, or redistributing it.
- Some entries are under public-domain terms and some under CC BY-SA. Do not
  assume that all scans share the same licence.
- A scan must receive a manually verified line segmentation and transcription
  before it contributes to CER/WER or line-detection metrics.
- Keep provenance, source rights, and the resulting reference JSON together
  locally. Do not add copyrighted or personal archival scans to the public repo.

The repository README contains both a short at-a-glance count and a separate
current-status count that do not agree. Use its live scan-level index, not a
copied aggregate count, when planning any ingestion.

## Character-level auxiliary set: HHD_v0.2

Sources:
- https://zenodo.org/records/6855441
- https://tc11.cvc.uab.es/datasets/HHD_v0_1

HHD_v0.2 is a corrected-label subset of isolated handwritten Hebrew characters
collected from hand-filled forms. It is not a line/page transcription corpus.
It may be useful for a separate character-classification experiment, but it
cannot validate word recognition, line segmentation, or reading order.

The TC-11 listing for HHD_v0.1 shows a CC BY-ND 3.0 licence. Confirm the
licence attached to the exact Zenodo v0.2 archive before use; do not assume that
the version's terms are identical. Treat the character images as a separate
character-classification resource, and do not transform or redistribute them
unless the applicable licence permits it. Do not mix this set into the modern
line benchmark.

## Synthetic development data: DiffusionPen Hebrew Handwriting

Source: https://huggingface.co/datasets/cyttic/diffusionpen-hebrew-handwriting

The dataset card describes about 150,000 synthetic Hebrew line images in 491
writer styles, with train/validation/test splits separated by style. It is
useful as a possible development or augmentation source, subject to its
published licence and model/data provenance.

Important limitation: the images are generated and quality-filtered by an OCR
pass. Synthetic results must be reported separately from real handwritten
documents. Never use synthetic CER as a substitute for real-writer validation.

## External recognizer candidate: Mishkefet / heb-ocr

Source: https://github.com/itayinbarr/heb-ocr

This is a separately maintained Hebrew cursive line recognizer with published
weights and an MIT-licensed code repository. Its reported leaderboard results
make it a useful candidate for a later A/B comparison. Those reported results
are not KITAV measurements and must not be copied into KITAV's own rankings.

Before integrating it, verify the exact weight revision, model licence, runtime,
input/output contract, and CPU performance. Add it as an optional isolated
engine; do not replace HeOCR's current reader until it wins on the same
human-verified test set.

## Evaluation rules for KITAV

- Preserve the original held-out test split. Do not tune thresholds or decoder
  priors on test results.
- Keep a separate development set for experiments and a final untouched test
  set for reporting.
- Store dataset name, licence/access revision, config/split, model name and
  SHA-256, normalisation rules, and execution settings beside every report.
- Report micro and per-line median CER/WER plus multiset reference-word
  coverage. For benchmark-style comparison, report the nonblank/non-error
  median and micro scores and count blank/error outputs separately. Also report
  an all-samples CER/WER that penalizes every blank or failed read. Higher word
  coverage is better; lower CER/WER is better.
- Keep line-recognition metrics separate from line-detection F1 and reading
  order. A recognizer tested on supplied gold crops has not been tested on
  automatic segmentation.
- Do not report confidence as accuracy. Confidence is a model signal, not a
  calibrated probability of correctness.
- Keep images, transcripts, and benchmark caches out of public CI and the
  public repository. CI should use synthetic fixtures only.
