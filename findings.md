# AI Document Intelligence System

Can a reviewer prefill expense records from receipt text? The pipeline accepts SROIE transcriptions with bounding boxes. A scan would first need a separate OCR engine. The pipeline groups boxes into rows, proposes item rows, ranks field candidates with three random forests, validates values and exports an audit table. Run extract(rows(path), field) with a matching CSV and a trained model to process another receipt.

The sample contains 120 documents with 12 to 59 rows each. Training used 90 documents. On the other 30, normalized matches were 17 merchant names, 29 dates and 29 numeric totals. Currency symbols are ignored. Date and currency parsing were refined after reviewing this split, so these are development results. Use a fresh merchant-separated test set before deployment.

Long merchant names span rows and registration numbers can be appended. Receipt 010 shows a price fragment mistaken for a date. Receipt 018 returned 68.87 instead of 73.00. Require reviewer confirmation before payment, especially for names, and reconcile amounts against item sums. The 0.75 review threshold is illustrative. Scores are uncalibrated. Item rows are heuristic and lack separate ground truth.
