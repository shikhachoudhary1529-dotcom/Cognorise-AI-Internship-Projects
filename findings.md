# NLP Sentiment Analysis

Can a review team sort feedback into positive and negative queues? After cleaning, 49,577 distinct reviews remain, split almost evenly between classes. Common topic words appear on both sides. TF-IDF uses individual words and two-word phrases to distinguish opinions.

Logistic regression reached 91.3% accuracy on 9,916 test reviews, compared with 88.9% for Naive Bayes. Inspect errors.csv for confident mistakes. One positive review opens with an expectation of hating the film before describing enjoyment. Another review labelled negative repeatedly praises the film, suggesting a possible annotation issue.

Use aggregate trends to prioritize feedback review. Sample both queues manually and validate on real customer messages before applying this movie model to support tickets. Mixed opinions and neutral comments need additional labels.
