# NLP Sentiment Analysis using Machine Learning

## Project Overview

This project focuses on building a Natural Language Processing (NLP) model to classify movie reviews as positive or negative.

The IMDb movie reviews dataset was used to train a Logistic Regression model that identifies sentiment from written text.

## Dataset

- **Dataset:** IMDb Movie Reviews
- **Total reviews:** 50,000
- **Positive reviews:** 25,000
- **Negative reviews:** 25,000
- **Features:** Review text and sentiment label
- **Dataset source:** [IMDb Dataset on GitHub](https://github.com/Ankit152/IMDB-sentiment-analysis)

The dataset is balanced, containing equal numbers of positive and negative reviews.

## Technologies and Libraries

- Python
- Google Colab
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Regular Expressions (re)

## Project Workflow

1. Loaded the IMDb movie reviews dataset.
2. Explored the dataset and checked for missing values.
3. Analysed the distribution of positive and negative reviews.
4. Cleaned text by removing HTML tags, converting text to lowercase, and normalizing whitespace.
5. Split the dataset into training and testing sets (80:20).
6. Applied TF-IDF vectorization to convert text into numerical features.
7. Trained a Logistic Regression classification model.
8. Evaluated the model using classification metrics.
9. Tested the model with new movie reviews.
10. Experimented with stop-word handling to preserve important negation words.

## Model

**Algorithm:** Logistic Regression

**Text Vectorization:** TF-IDF (Term Frequency-Inverse Document Frequency)

The TF-IDF vectorizer converts text into numerical features, which the Logistic Regression model uses to predict whether a review is positive or negative.

## Model Performance

### Original Model

| Metric | Score |
|---|---:|
| Accuracy | 88.92% |
| Precision | 88.17% |
| Recall | 89.90% |
| F1 Score | 89.03% |

### Updated Preprocessing Experiment

After modifying stop-word handling to preserve negation words such as "no", "not", and "nor":

| Metric | Score |
|---|---:|
| Accuracy | 88.90% |
| F1 Score | 89.02% |

The updated preprocessing experiment produced nearly identical results. Preserving negation words did not measurably improve overall performance on this test split.

## Key Learnings

- Understanding Natural Language Processing fundamentals.
- Cleaning and preprocessing text data.
- Understanding TF-IDF vectorization.
- Preventing data leakage by fitting the vectorizer only on training data.
- Training a Logistic Regression classifier.
- Evaluating classification models using accuracy, precision, recall, and F1 score.
- Making predictions on unseen movie reviews.
- Experimenting with preprocessing techniques and comparing results.

## Limitations

- The model was evaluated on one train-test split.
- Performance may differ on reviews from other sources.
- TF-IDF does not fully understand context, sarcasm, or complex language.
- Logistic Regression may struggle with subtle meanings and ambiguous reviews.

## Future Improvements

- Compare Logistic Regression with Naive Bayes and other machine learning algorithms.
- Experiment with different TF-IDF configurations.
- Explore word embeddings and transformer-based models.
- Perform more detailed error analysis.
- Evaluate the model on additional datasets.

## Conclusion

This project demonstrates an end-to-end NLP sentiment classification workflow using TF-IDF and Logistic Regression.

The model achieved approximately **89% test accuracy**, providing practical experience in text preprocessing, feature extraction, machine learning, and model evaluation.
