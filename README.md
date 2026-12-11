# CIS617-review-analytics
**Course:** CIS617_Text Analytics - Covers methods for turning unstructured text into business insight, including text cleaning, bag of words, named entity recognition, sentiment analysis, topic modeling, text summarization, and retrieval-augmented generation (RAG) with large language models.

# CIS617: Research Medical Center ER Patient Experience Analysis
## Project Overview

This repository contains my course project for CIS617: Text Analytics.

The project analyzes public Google Maps reviews of the Research Medical Center Emergency Room (ER) in Kansas City, Missouri. Each unit of the course added one text analytics technique to the same Colab notebook, and every result was linked back to star ratings, review dates, and other numerical fields. The goal is to show the ER what patients praise, what drives low ratings, and which operational changes would most likely raise the rating.

The work was built across Units 2 to 7:

| Unit | Technique | Main question answered |
|---|---|---|
| 2 | Data collection and exploration | What does the review data look like? |
| 3 | Bag of words and named entity recognition (NER) | Which words, services, people, and time spans do patients mention? |
| 4 | VADER sentiment analysis | How positive or negative is the text, and does it match the stars? |
| 5 | LDA topic modeling | What themes run through all, negative, and positive reviews? |
| 6 | Text summarization (TextRank vs. Pegasus) | Can long reviews be shortened without losing the complaint? |
| 7 | Retrieval-augmented generation (RAG) | Can managers ask plain questions and get answers grounded in real reviews? |

## Repository Contents

```text
Research_Medical_Center_ER_Patient_Experience_Analysis.ipynb   Full Colab notebook with code, outputs, and notes (Units 2 to 7)
README.md                     This report
images/                       Charts exported from the notebook
```

The review CSV files are not included because the reviews contain personal health stories. The notebook shows how to collect them again with Apify.

## Privacy and Cleaning Before Upload

Before this notebook was made public:
- The Google Drive folder path was replaced with `/content/drive/MyDrive/YOUR_PROJECT_FOLDER`.
- The Apify API token was never typed into the notebook. It is read from Colab Secrets with `userdata.get('APIFY_TOKEN')`.
- Colab account metadata (user ID and display name saved with each cell) was removed.
- Google review IDs in printed tables were replaced with `[review_id hidden]`.
- Reviewer names, profile links, and photos were never collected (`"personalData": False` in the Apify settings).

The Place ID in the notebook belongs to the business listing, not to a person.

## How to Run the Notebook

1. Open `Research_Medical_Center_ER_Patient_Experience_Analysis.ipynb` in Google Colab.
2. Set the runtime to GPU (Runtime > Change runtime type > T4 GPU). Units 6 and 7 load transformer models.
3. Add an Apify API token in Colab Secrets with the name `APIFY_TOKEN`.
4. Change `path` in the setup cell to a folder in your own Google Drive.
5. Run the cells from top to bottom. Each unit saves a CSV that the next unit reads.

Main libraries: `pandas`, `matplotlib`, `seaborn`, `nltk`, `spacy`, `scikit-learn`, `wordcloud`, `pytextrank`, `transformers`, `sentence-transformers`, `scipy`, and `apify-client`.

---

## 1. The Business

**Research Medical Center Emergency Room**
2316 E Meyer Blvd, Kansas City, MO 64132. Open 24 hours, 7 days a week.

Research Medical Center opened in 1886 as the German Hospital and is now a 590-bed teaching hospital, one of the HCA Midwest Health hospitals in the Kansas City area ([Research Medical Center, n.d.-a](https://www.hcamidwest.com/locations/research-medical-center/about-us)). The ER is a Level I Trauma Center, Comprehensive Stroke Center, and Chest Pain Center that serves patients from about a 150-mile region ([Research Medical Center, n.d.-b](https://www.hcamidwest.com/locations/research-medical-center/specialties/emergency-care)). The system is also growing its emergency footprint, including a $35 million expanded Brookside ER ([HCA Midwest Health, 2025](https://www.hcamidwest.com/about-us/newsroom/research-medical-center-breaks-ground-on-expanded-35-million-dollar-brookside-er)).

**Why this business?** The ER listing on Google Maps averages 3.6 stars, while the main hospital listing sits near 4.3 ([Nursa, n.d.](https://nursa.com/facilities/research-medical-center-kansas-city-mo)). The ER is often a patient's first contact with the hospital, so a weaker ER reputation can affect the whole system. Online ER reviews also reflect wait times, communication, and staff behavior that patients care about ([Kilaru et al., 2016](https://qualitysafety.bmj.com/content/qhc/25/1/14.full.pdf); [Agarwal et al., 2019](https://doi.org/10.1016/j.annemergmed.2018.09.029)).

**Business questions**
1. How have ratings changed over time?
2. What topics show up in negative reviews compared with positive ones?
3. What drives dissatisfaction in the lowest-rated reviews?
4. How does the ER respond to reviews?

[Research Medical Center ER](images/er_cover.jpg)

---

## 2. The Review Dataset

| Item | Detail |
|---|---|
| Source | Google Maps reviews of "Research Medical Center Emergency Room" |
| Collection tool | Apify actor `compass/google-maps-reviews-scraper` called from Colab with `apify-client` |
| Settings | Place ID `ChIJFdc-WonlwIcRj0xEOjkYa-c`, up to 300 reviews, newest first, English, personal data off |
| Final pull | 300 reviews, 51 columns |
| Reviews with written text | 192 (108 were star-only) |
| Date range | November 2018 to November 2026 |
| Average rating | 3.6 (median 5.0) |
| Owner response rate | 94.3% |

**Key columns used:** `rating`, `snippet` (review text), `iso_date`, `responseFromOwnerText`, plus fields created in the notebook (`review_text`, `review_year`, `word_count`, `has_text`, `has_owner_response`, `rating_group`).

**Rating distribution**

| Stars | Reviews | Percent |
|---|---|---|
| 1 | 74 | 24.7% |
| 2 | 14 | 4.7% |
| 3 | 26 | 8.7% |
| 4 | 30 | 10.0% |
| 5 | 156 | 52.0% |

| Rating group | Reviews | Percent |
|---|---|---|
| Negative (1 to 2 stars) | 88 | 29.3% |
| Neutral (3 stars) | 26 | 8.7% |
| Positive (4 to 5 stars) | 186 | 62.0% |

[Rating distribution](images/24_rating_distribution.png)
[Share of negative, neutral, and positive reviews](images/23_share_of_negative_neutral_and_positive_reviews.png)

The ratings are polarized. Most patients give 5 stars or 1 star, with few in between. This is common for ER reviews, where one visit is either a relief or a crisis.

---

## 3. Executive Summary of the Analysis

### Unit 2: Data Collection and Exploratory Analysis

**What was done:** Collected the reviews through the Apify API, saved them as `reviews.csv`, then explored ratings, review length, yearly trends, and owner responses.

**Results**

| Stars | Written reviews | Mean words | Median words | Longest |
|---|---|---|---|---|
| 1 | 61 | 94.1 | 66.0 | 454 |
| 2 | 10 | 56.6 | 41.5 | 146 |
| 3 | 12 | 33.2 | 22.5 | 105 |
| 4 | 12 | 27.3 | 18.5 | 68 |
| 5 | 97 | 37.2 | 26.0 | 318 |

| Year | Reviews | Average rating |
|---|---|---|
| 2022 | 23 | 3.65 |
| 2023 | 14 | 2.71 |
| 2024 | 28 | 2.96 |
| 2025 | 126 | 3.83 |
| 2026 | 102 | 3.70 |

Owner response rate: 95.5% for negative reviews, 88.5% for neutral, and 94.6% for positive.

[Review length by star rating](images/21_review_length_by_star_rating.png)
[Review volume and average rating by year](images/20_review_volume_and_average_rating_by_year.png)

**What it means:** One-star reviewers write about 2.5 times more than five-star reviewers (median 66 vs. 26 words). Unhappy patients explain what went wrong in detail, so the low-star text holds the most useful information. Ratings dipped in 2023 and 2024 and recovered in 2025 as review volume rose sharply. Management already replies to almost every review.

**Business use:** Read long one-star reviews first, since they describe exactly where the visit broke down. The high response rate is a strength, but replies should lead to fixes, not only apologies.

### Unit 3: Bag of Words and Named Entity Recognition

**What was done:** Cleaned the text with three layers of stopwords (NLTK, ER-specific words such as "er" and "hospital", and filler words), counted the most common words, and compared word use across rating groups. Then ran spaCy `en_core_web_sm` with a custom `EntityRuler` that adds a `SERVICE` label for ER areas (imaging, discharge, triage, security, and more) and tags staff, sister hospitals, and competitors.

**Bag of words results**

Stopword removal kept 4,399 of 10,858 words (41%), with 1,637 unique words.

| Word | Negative (1 to 2) | Positive (4 to 5) | Gap |
|---|---|---|---|
| hours | 25.4% | 2.8% | +22.6 |
| experience | 25.4% | 8.3% | +17.1 |
| never | 19.7% | 2.8% | +16.9 |
| pain | 16.9% | 8.3% | +8.6 |
| great | 7.0% | 20.2% | -13.2 |
| staff | 15.5% | 31.2% | -15.7 |
| care | 21.1% | 41.3% | -20.2 |

(Values are the share of reviews in each group that use the word.)

[Color-coded sentiment word counts](images/02_color_coded_sentiment_word_counts.png)
[Which reviews mention which top words](images/18_which_reviews_mention_which_top_words.png)

**NER results**

| Metric | Value |
|---|---|
| Entities found before cleaning | 512 |
| Entity mentions after cleaning | 375 |
| Unique entities | 154 |
| Reviews with at least one entity | 119 of 192 (62.0%) |
| Mentions from custom rules | 219 |
| Mentions from the pretrained model | 156 |

| ER service | Reviews | Average stars | % negative |
|---|---|---|---|
| Security | 11 | 2.7 | 58.3 |
| Imaging (X-ray, CT, MRI, ultrasound) | 9 | 1.7 | 78.6 |
| Discharge | 8 | 1.7 | 77.8 |
| Check-in / front desk | 7 | 2.4 | 71.4 |
| Ambulance / EMS | 6 | 2.4 | 57.1 |
| ICU | 3 | 5.0 | 0.0 |
| Lab / bloodwork | 3 | 1.0 | 100.0 |

Wait times stated in reviews: 18 reviews give a length of time, and 17 of them are negative. Negative reviews report a median wait of 3 hours, a mean of 6 hours, and a maximum of 22 hours.

Eight reviews (4.2%) name another hospital. Twenty mentions name individual staff members.

[Entity mentions by category](images/17_entity_mentions_by_category.png)
[Entity types by rating group](images/13_entity_types_by_rating_group.png)
[Rating group mix for each ER service](images/15_rating_group_mix_for_each_er_service.png)
[Wait times patients mention](images/14_wait_times_patients_mention_in_er_reviews.png)

**What it means:** "Hours" is the clearest warning word. It appears in 1 of every 4 negative reviews but almost never in positive ones. Positive reviews talk about people ("care", "staff", "great"), while negative reviews talk about time and process. NER makes this precise: 45% of negative reviews name a time span and 37% name an ER service, compared with 15% and 15% in positive reviews. Imaging and discharge are the lowest-rated services, while the ICU is praised every time it is named. The custom rules added most of the useful entities, which matches research showing that tailored pipelines beat general models in healthcare text ([Kocaman et al., 2025](https://doi.org/10.2196/59251)).

**Business use:** Treat waits over 3 hours as a quality alarm, since every review mentioning long waits is unhappy. Focus process fixes on imaging and discharge. Use named-staff praise for recognition and coaching.

### Unit 4: Sentiment Analysis with VADER

**What was done:** Scored each written review with NLTK's VADER (negative, neutral, positive, and compound scores), labeled it Positive, Neutral, or Negative, and compared the scores with star ratings, years, and word lists.

**Results (192 reviews)**

| Label | Reviews | Percent |
|---|---|---|
| Positive | 121 | 63.0% |
| Negative | 59 | 30.7% |
| Neutral | 12 | 6.2% |

Compound score: mean 0.23, median 0.47, standard deviation 0.66.

| Stars | Reviews | Mean compound | Median compound |
|---|---|---|---|
| 1 | 61 | -0.41 | -0.61 |
| 2 | 10 | -0.03 | 0.00 |
| 3 | 12 | 0.02 | 0.03 |
| 4 | 12 | 0.46 | 0.64 |
| 5 | 97 | 0.66 | 0.78 |

- Pearson correlation between compound score and stars: r = 0.73
- Spearman rank correlation: rho = 0.70, p < 0.0001
- Agreement between the VADER label and the star group: 76.6%
- 17 low-star reviews scored positive and 6 high-star reviews scored negative

[Sentiment compound boxplot by rating](images/10_sentiment_compound_boxplot_by_rating.png)
[Interdependencies between scores](images/25_interdependencies_between_scores.png)
[Sentiment and rating trends over time](images/09_sentiment_and_rating_trends_over_time.png)
[Sentiment word clouds](images/08_sentiment_word_clouds.png)

**What it means:** Text sentiment tracks star ratings closely, so VADER can score feedback that has no stars, such as survey comments or emails. The mismatches show its limits. Several one-star reviews scored positive because they used polite or clinical words ("thank you", "care") while describing a bad visit. Sentiment also confirms the timeline: 2024 had the lowest average sentiment (-0.11, 2.53 stars), and 2025 recovered (0.29, 3.61 stars).

**Business use:** Use VADER as a fast first filter, then have a person read the mismatched reviews. Test a healthcare-tuned model such as BERT or Flair for better accuracy on medical language ([Aggarwal et al., 2025](https://doi.org/10.7759/cureus.88902)).

### Unit 5: Topic Modeling with LDA

**What was done:** Built Latent Dirichlet Allocation (LDA) models with `scikit-learn`, added custom stopwords, compared 2 to 5 themes, and chose 3 themes. Ran the model three times: on all reviews, on the 30% most negative reviews, and on the 30% most positive reviews. Each theme was profiled with average stars and VADER sentiment.

**All reviews (192)**

| Theme | Top words | Share | Avg. stars | % 1 to 2 stars | Avg. compound |
|---|---|---|---|---|---|
| 1. Staff Compassion & Professionalism | everyone, professional, kind, everything, efficient | 32.8% | 4.10 | 20.6 | 0.43 |
| 2. Wait Times & Operational Issues | doctor, waiting, horrible, thank, feel | 37.5% | 2.93 | 48.6 | 0.21 |
| 3. Clinical Care & Nursing | well, long, nurses, treated, ever | 29.7% | 3.18 | 40.4 | 0.03 |

**Most negative 30% (57 reviews, 2.14 average stars)**

| Theme | Top words | Share | Avg. stars |
|---|---|---|---|
| Wait Times & Pain Management | horrible, pain, stay, ever, nurses | 38.6% | 2.18 |
| Urgent Care & General Dissatisfaction | trauma, kind, rude, iv, someone | 26.3% | 2.27 |
| Poor Treatment & Care Quality | better, prescription, pain, needed, another | 35.1% | 2.00 |

**Most positive 30% (57 reviews, 4.72 average stars)**

| Theme | Top words | Share | Avg. stars |
|---|---|---|---|
| Compassionate Clinical Care & Teamwork | everyone, feel, quick, hit, helpful | 49.1% | 4.75 |
| Efficient Staff & Quality Service | professional, saved, efficient, friendly, kind | 26.3% | 4.67 |
| Professionalism & Pain Management | nurses, thanks, pain, thank, stay | 24.6% | 4.71 |

[Theme comparison distribution plots](images/05_theme_comparison_distribution_plots.png)
[Most negative 30% themes](images/07_most_negative_30_percent_themes.png)
[Most positive 30% themes](images/06_most_positive_30_percent_themes.png)

**What it means:** Wait times and operations form the largest theme (37.5%) and the lowest-rated one (2.93 stars). Staff kindness and professionalism form the highest-rated theme (4.10 stars). Words such as "rude", "security", "worst", and "prescription" appear only in negative themes, while "professional", "quick", "saved", and "friendly" appear only in positive ones. Pain shows up on both sides, so pain control can make or break a visit. Topic modeling of online reviews has been used the same way for hospital quality improvement ([Hsu & Chiu, 2026](https://doi.org/10.3390/healthcare14111580)).

**Business use:** Protect the strength (staff compassion) and fix the weakness (waiting and flow). Pain reassessment during long waits addresses both negative themes at once.

### Unit 6: Text Summarization

**What was done:** Picked the 10 longest five-star and 10 longest one-star reviews. Created extractive summaries with TextRank (`pytextrank`, 1 sentence) and abstractive summaries with Google's Pegasus transformer (30 to 64 tokens). Tested 12 length settings to make the two methods comparable, then checked tone, invented facts, and which ER issues each summary kept.

**Results**

| Group | Full review (words) | TextRank | Pegasus |
|---|---|---|---|
| Highest-rated | 139 | 30 | 29 |
| Lowest-rated | 282 | 30 | 29 |

| Check | TextRank | Pegasus |
|---|---|---|
| Tone kept (highest / lowest) | 80% / 60% | 50% / 60% |
| Summaries flagged for invented names, places, or times | 0 | 18 of 20 |
| Issues kept from the lowest-rated reviews | Pain 5 of 6, staff attitude 3 of 5, wait 3 of 7 | 0 |

Pegasus invented facts such as "the University of Nebraska Medical Center", "the Royal Victoria Hospital", and "the Leapfrog Group". Billing and discharge complaints were dropped by both methods.

[Average words: full review vs. each summary](images/04_average_words_full_review_vs_each_summary.png)
[Lowest-rated issues kept in each summary](images/03_lowest_rated_issues_kept_in_summaries.png)

**What it means:** TextRank copies real sentences, so it never invents facts and keeps more complaints. Pegasus writes smoother text but filled gaps with news-style details from its training data, which is a known risk for abstractive models ([Shakil et al., 2024](https://doi.org/10.1016/j.neucom.2024.128255)).

**Business use:** Send managers a weekly TextRank digest of new long reviews. Do not use abstractive summaries for patient feedback without human checks.

### Unit 7: Retrieval-Augmented Generation (RAG)

**What was done:** Turned each review into a 384-number embedding with `all-MiniLM-L6-v2`, built a search index of 192 reviews, and connected it to the small language model `Qwen2.5-0.5B-Instruct`. Asked manager-style questions with and without retrieved reviews, checked citations, filtered by star group, and audited retrieval against a keyword count.

**Results**
- Without reviews, the model gave generic hospital answers (infections, complications, privacy) not tied to this ER.
- With reviews, answers quoted real reviews and cited them by number, for example [136], [62], [76], [35], and [115].
- Embeddings matched meaning, not only words: "I waited 8 hours in the hallway" and "It took forever to be seen" scored 0.37 similarity with no shared words.
- Across 12 logged runs, no answer cited a review that was not retrieved, but some answers gave no citations at all.
- Filtering by stars gave clear contrasts: low-star answers described poor attention and disrespect, while high-star answers praised professionalism and attentiveness.

**Retrieval audit**

| Issue | Reviews mentioning | % of those 1 to 2 stars | Precision, top 5 | Recall, top 30 |
|---|---|---|---|---|
| Wait time and speed | 45 | 62.2 | 80% | 33.3% |
| Pain and medication | 33 | 54.5 | 60% | 51.5% |
| Imaging and tests | 21 | 52.4 | 80% | 61.9% |
| Discharge | 12 | 75.0 | 40% | 50.0% |
| Billing | 9 | 100.0 | 0% | 44.4% |
| Kind, caring staff | 27 | 11.1 | 40% | 40.7% |

**Counting test:** For "How many patients complain about long waits?" the model answered "2026 patients". The real count over all 192 reviews is 45 (28 low-star, 15 high-star, 2 middle). Reading 5, 10, 20, and 30 reviews showed the model only 5, 8, 11, and 17 of those wait reviews.

[Retrieval audit](images/01_week7_retrieval_audit.png)
[k vs. true count](images/00_week7_k_vs_true_count.png)

**What it means:** RAG is good at "what are patients saying about X" questions because it grounds answers in real reviews. It cannot count, since it only sees the few reviews it retrieves. This matches reviews of RAG in healthcare, which recommend human checks and clear limits on use ([Amugongo et al., 2025](https://doi.org/10.1371/journal.pdig.0000877); [Liu et al., 2025](https://doi.org/10.1093/jamia/ocaf008)).

**Business use:** Use RAG as a question-and-answer tool for managers, and use pandas or SQL for any "how many" or trend question.

---

## 4. Text Analytics Combined with Numerical Analysis

Two examples from the notebook show how text results become stronger when joined with non-text data.

**Example 1: VADER sentiment vs. star ratings (Unit 4)**

The VADER compound score (from text) was compared with the star rating (a number each reviewer chose). The Spearman correlation is rho = 0.70 (p < 0.0001), and the median compound score rises from -0.61 at 1 star to 0.78 at 5 stars. The cross-tab of VADER labels against star groups showed 76.6% agreement and pointed to 23 reviews where text and stars disagree.

[Sentiment by star rating](images/26_sentiment_by_star_rating.png)

**Example 2: NER wait times vs. star ratings (Unit 3)**

NER pulled `TIME` entities such as "6 hours" out of the text, and the notebook converted them into a numeric `wait_hours` column. Joined with star ratings, 17 of the 18 reviews that state a wait are negative, with a median of 3 hours and a maximum of 22 hours. NER service tags joined with stars also show imaging and discharge at 1.7 average stars.

**Benefits for Research Medical Center ER**
- **Validation:** The strong link between sentiment and stars shows the text scores are trustworthy, so the ER can score comments that have no rating, such as surveys, emails, and call notes.
- **Explanation:** Stars show that patients are unhappy. Text shows why. A 1-star rating alone says nothing about imaging or a 6-hour wait.
- **Measurable targets:** Turning text into numbers (wait hours, service ratings) gives managers clear targets, such as "no unupdated wait over 3 hours", that can be tracked every month.
- **Early warning:** Mismatches between text and stars flag reviews that need a human read, and yearly sentiment shows whether changes are working before the star average moves.

Research on patient feedback supports this mix of text and structured data for quality improvement ([Momtaz et al., 2026](https://doi.org/10.1371/journal.pdig.0000739); [Sehgal et al., 2025](https://doi.org/10.1001/jamanetworkopen.2025.24505)).

---

## 5. Conclusion and Operational Steps

Across six techniques, the same story holds. Patients praise the people and criticize the process. Staff compassion is the ER's strongest asset (4.10-star theme, "care" and "staff" in positive reviews), while waiting, imaging, discharge, and pain control drive the low ratings. Every review that mentions a long wait is negative, and imaging and discharge average 1.7 stars.

**Operational steps**

1. **Waiting-room rounding.** Start a 3-hour wait trigger. A nurse or patient liaison checks in with every waiting patient at 3 hours and gives updates every 30 minutes after that, including pain reassessment.
2. **Imaging and discharge communication.** Tell patients the expected time for scans and results. Use a discharge checklist that covers results, medications, follow-up, and billing questions before a patient leaves.
3. **Recognize named staff.** Share praise for named employees with their managers each month, and use named complaints for private coaching.
4. **Improve sentiment scoring.** Keep VADER as a first pass, review mismatched reviews by hand, and test BERT or Flair on medical language.
5. **Weekly review digest.** Send leaders a TextRank summary of new long reviews each week, with no abstractive rewriting.
6. **Use the right tool for each question.** Use RAG for "what are patients saying" questions and pandas or SQL for counts and trends.
7. **Monthly monitoring pipeline.** Collect new reviews each month with the Apify API, store them in one table, rerun sentiment, NER, and topic models, track wait mentions, imaging and discharge ratings, and sentiment by month on a dashboard, and govern the process with privacy rules and human review of AI answers ([Liu et al., 2025](https://doi.org/10.1093/jamia/ocaf008)).

Progress can be measured with the same numbers used in this report: the share of negative reviews that mention hours, the average stars for imaging and discharge, the monthly VADER average, and the overall star rating.

---

## References

Agarwal, A. K., Mahoney, K., Lanza, A. L., Klinger, E. V., Asch, D. A., Fausti, N., Tufts, C., Ungar, L., & Merchant, R. M. (2019). Online ratings of the patient experience: Emergency departments versus urgent care centers. *Annals of Emergency Medicine, 73*(6), 631–638. https://doi.org/10.1016/j.annemergmed.2018.09.029

Aggarwal, I., Joseph, S., Jaganathan, N., Patel, A., Kumar, V., & Devarapalli, M. (2025). Sentiment analysis in healthcare: A comparison of VADER, BERT, and Flair NLP models on patient reviews of pain management physicians. *Cureus, 17*(7), Article e88902. https://doi.org/10.7759/cureus.88902

Amugongo, L. M., Mascheroni, P., Brooks, S., Doering, S., & Seidel, J. (2025). Retrieval augmented generation for large language models in healthcare: A systematic review. *PLOS Digital Health, 4*(6), Article e0000877. https://doi.org/10.1371/journal.pdig.0000877

Google. (n.d.). *Research Medical Center Emergency Room* [Google Maps reviews]. Retrieved October 31, 2026, from https://www.google.com/maps/search/?api=1&query=Research%20Medical%20Center%20Emergency%20Room&query_place_id=ChIJFdc-WonlwIcRj0xEOjkYa-c

HCA Midwest Health. (2025, October 20). *Research Medical Center breaks ground on expanded $35 million Brookside ER*. https://www.hcamidwest.com/about-us/newsroom/research-medical-center-breaks-ground-on-expanded-35-million-dollar-brookside-er

Hsu, S.-H., & Chiu, S.-F. (2026). Online patient reviews for continuous quality improvement: Topic modeling of hospital service quality in Taiwan and the United States. *Healthcare, 14*(11), Article 1580. https://doi.org/10.3390/healthcare14111580

Johnson, K. D., Bader, K., Lee, R. C., Punches, B., McCabe, E. E., Qi, M., & Koshoffer, A. (2026). Using online reviews to assess important healthcare components in Ohio emergency care facilities. *International Emergency Nursing, 86*, Article 101820. https://doi.org/10.1016/j.ienj.2026.101820

Kilaru, A. S., Meisel, Z. F., Paciotti, B., Ha, Y. P., Smith, R. J., Ranard, B. L., & Merchant, R. M. (2016). What do patients say about emergency departments in online reviews? A qualitative study. *BMJ Quality & Safety, 25*(1), 14–24. https://qualitysafety.bmj.com/content/qhc/25/1/14.full.pdf

Kocaman, V., Cheng, F.-Y., Bonis, J., Raut, G., Timsina, P., Talby, D., & Kia, A. (2025). Exploring named entity recognition potential and the value of tailored natural language processing pipelines for radiology, pathology, and progress notes in clinical decision support: Quantitative study. *JMIR AI, 4*, Article e59251. https://doi.org/10.2196/59251

Liu, S., McCoy, A. B., & Wright, A. (2025). Improving large language model applications in biomedicine with retrieval-augmented generation: A systematic review, meta-analysis, and clinical development guidelines. *Journal of the American Medical Informatics Association, 32*(4), 605–615. https://doi.org/10.1093/jamia/ocaf008

Momtaz, P., Noaeen, M., Samsel, K., Seeman, N., Cribb, R., Ahmed, S. I., Verma, A., Aleman, D. M., & Shakeri, Z. (2026). From patient voices to policy: Data analytics reveals patterns in Ontario's hospital feedback. *PLOS Digital Health, 5*(2), Article e0000739. https://doi.org/10.1371/journal.pdig.0000739

Neumann, M., King, D., Beltagy, I., & Ammar, W. (2019). ScispaCy: Fast and robust models for biomedical natural language processing. In *Proceedings of the 18th BioNLP Workshop and Shared Task* (pp. 319–327). Association for Computational Linguistics. https://aclanthology.org/W19-5034.pdf

Nursa. (n.d.). *Research Medical Center, Kansas City, MO*. Retrieved October 30, 2026, from https://nursa.com/facilities/research-medical-center-kansas-city-mo

Petty, J. (2024, September 17). *Text analysis without AI: Lexical density, string similarity, readability & other metrics*. GreenFlux Blog. https://blog.greenflux.us/text-analysis-without-ai-lexical-density-string-similarity-readability-other-metrics/

Research Medical Center. (n.d.-a). *About us*. HCA Midwest Health. Retrieved October 30, 2026, from https://www.hcamidwest.com/locations/research-medical-center/about-us

Research Medical Center. (n.d.-b). *Emergency room in Kansas City, MO*. HCA Midwest Health. Retrieved October 30, 2026, from https://www.hcamidwest.com/locations/research-medical-center/specialties/emergency-care

Research Medical Center. (n.d.-c). *Research Medical Center*. HCA Midwest Health. Retrieved October 30, 2026, from https://www.hcamidwest.com/en-US/locations/research-medical-center

Sehgal, N. K., Guntuku, S. C., Southwick, L., Merchant, R. M., & Agarwal, A. K. (2025). Online reviews of health care facilities. *JAMA Network Open, 8*(8), Article e2524505. https://doi.org/10.1001/jamanetworkopen.2025.24505

Shakil, H., Farooq, A., & Kalita, J. (2024). Abstractive text summarization: State of the art, challenges, and improvements. *Neurocomputing, 603*, Article 128255. https://doi.org/10.1016/j.neucom.2024.128255

## Author
Student Name: Regina Amy Huno

Course: CIS617_Text Analytics

Course Professor: Dr. Sahand Hajifar

