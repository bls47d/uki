# Üki

![Üki demo using a synthetic résumé](docs/preview.png)

Estimate tech salaries in Kazakhstan from a résumé.

**Stack** · Multilingual E5 Small + ridge regression + Python

[![Try Üki](https://img.shields.io/badge/Try%20%C3%9Cki-2563EB?style=flat-square&logo=telegram&logoColor=white)](https://t.me/resumeworthBot)
[![Dataset](https://img.shields.io/badge/Dataset-5B3AC7?style=flat-square)](data/vacancies.csv)
[![Engine](https://img.shields.io/badge/Engine-25324A?style=flat-square)](uki/market/semantic.py)

Send your CV as a PDF to [@resumeworthBot](https://t.me/resumeworthBot) to get your card.

## Example output

<img src="docs/example-card.png" alt="Üki salary card showing an estimate of ₸1.07 million per month for a fictional software engineer" width="560">

## From résumé to salary estimate

Üki estimates pay by finding jobs that fit the work shown on a résumé.\
It checks for both similar work and a realistic experience level.\
Pay from the closest suitable jobs carries the most weight.

**1. Read the résumé**

Üki first needs readable text and a clear picture of the person's work.\
pypdf reads the text, and Poppler helps recover columns and dates.\
Pages with fewer than 25 words go to Tesseract OCR, which reads\
English, Russian, and Kazakh. Üki keeps the version with more words.

Üki considers role dates, completed work, and academic background.\
Together, they guide which experience levels to search.

**2. Find jobs that involve similar work**

Üki encodes up to 8 passages as normalized 384-value vectors\
using [Multilingual E5 Small](https://huggingface.co/intfloat/multilingual-e5-small) on CPU with ONNX Runtime.\
It uses saved vectors from the same model for all 15,119 job listings.

Each job gets a cosine similarity score for every passage. Üki\
keeps the best score so a single strong passage can surface a job.\
Those scores tell Üki which jobs to look at first in the next step.

**3. Keep jobs that fit the person's experience**

Similarity can put a senior job near a student project on the same topic.\
Üki checks experience and pay eligibility before admitting a job.\
Where experience is known, jobs can ask for up to 12 months more.\
Each comparison can use up to 150 of its highest-scoring listings.

Üki explores several fields for early-career résumés.\
It averages scores for up to 5 close entry-level jobs per field.\
A field needs 3 matches and a score within 0.02 of the best field.

Within a field, Üki tries jobs in that field before related ones.\
A comparison needs 5 posted salaries. Examples of completed work\
can put junior jobs ahead of internships, and graduate research\
with under a year of work can lead to a junior-only comparison.

Concrete work for an employer can qualify a résumé for junior roles\
even when the dates are missing. Üki compares internships and junior\
roles using the average score of each group's 5 closest paid listings.

In the general search, a year of work or evidence of leading delivery\
rules out internships. If the person led delivery, Üki first checks\
the 20 closest senior, lead, or similar roles. If fewer than 5 list\
a salary it can use, Üki goes back to the broader search.

**4. Turn the shortlist into a pay estimate**

Üki starts with every posted salary in the shortlist.\
Closer matches count more in the average (exponential scale of 0.05).

Some close matches have no posted salary.\
Where allowed, Üki adds predictions for up to 10 of those matches.\
It takes the highest-ranked eligible listings first.\
Early-career estimates use posted pay only.\
For delivery roles, predicted salaries get half their usual weight.

Before a résumé arrives, Üki trains ridge regression on posted pay. It\
learns to predict monthly KZT pay from a job’s 384-value vector.\
It picks the penalty with the lowest mean absolute error on newer jobs,\
then retrains on all eligible posted salaries. It saves predictions\
for listings without a salary in the index used by the search.

The first card shows the estimate. Breakdown shows the pay range\
from the weighted 15th to 90th percentiles of posted salaries.

## Dataset

| 2025–2026 | Rows |
|---|---:|
| Advertised pay | 5,493 |
| Undisclosed pay | 9,626 |
| **Total** | **15,119** |

The [CSV](data/vacancies.csv) has one row per indexed job, with dates and source links.\
It includes titles, employers, role families, locations, and pay fields.\
Full job descriptions produced the vectors in the downloadable index.

**Which salaries count**

Use domestic monthly KZT offers. Skip part-time and flagged listings.\
Ignore explicit foreign currency and nonmonthly pay.\
Use the midpoint of a range. Add ₸200K to fill a missing upper bound.\
Subtract ₸300K for a missing lower bound, with a floor of zero.\
Accept midpoints from ₸65K to ₸12M.\
Reject closed ranges where the upper bound exceeds 6× the lower.\
Without currency, reject stated pay under ₸65K before filling bounds.\
Gross and net pay are used as quoted.

## Run the smoke test

Use Python 3.12.

```bash
python -m pip install -r requirements.txt
mkdir -p artifacts/e5
```

[Download both demo files](https://github.com/bls47d/uki/releases/tag/preview-data) and save them in `artifacts/`.

In `artifacts/e5/`, save the [E5 weights](https://huggingface.co/Xenova/multilingual-e5-small/resolve/761b726dd34fb93930e26aab4e9ac3899aa1fa78/onnx/model_quantized.onnx) as `model.onnx`.\
Save the [tokenizer](https://huggingface.co/Xenova/multilingual-e5-small/resolve/761b726dd34fb93930e26aab4e9ac3899aa1fa78/tokenizer.json) there as `tokenizer.json`.

```bash
python -m uki.market.semantic \
  artifacts/synthetic-resume.pdf \
  --index artifacts/semantic-index.npz --model artifacts/e5
python -m unittest discover -s tests
```

Estimate ₸1,067,677/month from 51 posted and 10 predicted salaries.\
Breakdown ₸525K–₸1.875M. The demo runs locally after setup.

## Code

[PDF extraction](uki/resume/pdf.py) · [Work evidence](uki/resume/evidence.py) · [Engine](uki/market/semantic.py) · [Index builder](uki/market/build_semantic_index.py)
