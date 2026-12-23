# Part C - Ticket Text Classification

## C1 - Text Cleaning

|    | ticket_text                                                                           | cleaned                                                                           | processed                                          |
|---:|:--------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------|:---------------------------------------------------|
|  0 | I was promised a refund but nothing has come back to my account, very disappointed!!! | i was promised a refund but nothing has come back to my account very disappointed | promis refund come account disappoint              |
|  1 | GOT PANEER INSTEAD OF CHICKEN, WRONG ITEM DELIVERED, THIS IS URGENT                   | got paneer instead of chicken wrong item delivered this is urgent                 | got paneer instead chicken wrong item deliv urgent |
|  2 | CARD WAS CHARGED AND THE APP SAYS PAYMENT PENDING, THIS IS URGENT                     | card was charged and the app says payment pending this is urgent                  | card charg app say payment pend urgent             |
|  3 | incomplete order delivered, the raita is absent https://help.example.com/t/6474       | incomplete order delivered the raita is absent                                    | incomplet order deliv raita absent                 |
|  4 | order delayed by almost an hour, nobody is updating me, thanks                        | order delayed by almost an hour nobody is updating me thanks                      | order delay hour updat thank                       |

|    | Word     | Stem     | Typical lemma   |
|---:|:---------|:---------|:----------------|
|  0 | delivery | deliveri | delivery        |
|  1 | received | receiv   | receive         |
|  2 | quality  | qualiti  | quality         |

Porter stemming was chosen because it groups related word forms for ticket classification. Lemmatization retains dictionary forms. Negation words are preserved because they can change meaning.

## C2 - Bag of Words and TF-IDF

|    | Matrix   |   Vocabulary size | Shape      |   Zero cells (%) |
|---:|:---------|------------------:|:-----------|-----------------:|
|  0 | BoW      |               173 | (900, 173) |          95.9923 |
|  1 | TF-IDF   |               173 | (900, 173) |          95.9923 |

- Ticket: I was promised a refund but nothing has come back to my account, very disappointed!!!
- Processed text: promis refund come account disappoint
- TF = 1/5 = 0.200000
- IDF = ln(900/129) = 1.942582
- TF-IDF = 0.200000 x 1.942582 = 0.388516

Five highest-scoring terms:

|    | Term       |   TF-IDF |
|---:|:-----------|---------:|
|  0 | come       |   0.7167 |
|  1 | promis     |   0.5627 |
|  2 | account    |   0.5225 |
|  3 | disappoint |   0.5079 |
|  4 | refund     |   0.3885 |

## C3 - Class Distribution

| category              |   Count |
|:----------------------|--------:|
| refund_status         |     150 |
| wrong_or_missing_item |     150 |
| payment_failure       |     150 |
| late_delivery         |     150 |
| app_or_account        |     150 |
| food_quality          |     150 |

## C4 - TF-IDF and Logistic Regression

- Stratified 80/20 split with random_state=42.
- Training tickets: 720
- Testing tickets: 180
- Training-only TF-IDF fitting on preprocessed text.

|                       |   precision |   recall |   f1-score |   support |
|:----------------------|------------:|---------:|-----------:|----------:|
| app_or_account        |      0.9032 |   0.9333 |     0.9180 |   30.0000 |
| food_quality          |      1.0000 |   0.9333 |     0.9655 |   30.0000 |
| late_delivery         |      0.9355 |   0.9667 |     0.9508 |   30.0000 |
| payment_failure       |      0.9375 |   1.0000 |     0.9677 |   30.0000 |
| refund_status         |      1.0000 |   0.9000 |     0.9474 |   30.0000 |
| wrong_or_missing_item |      0.9355 |   0.9667 |     0.9508 |   30.0000 |
| accuracy              |      0.9500 |   0.9500 |     0.9500 |    0.9500 |
| macro avg             |      0.9519 |   0.9500 |     0.9500 |  180.0000 |
| weighted avg          |      0.9519 |   0.9500 |     0.9500 |  180.0000 |

### Confusion matrix

|                       |   app_or_account |   food_quality |   late_delivery |   payment_failure |   refund_status |   wrong_or_missing_item |
|:----------------------|-----------------:|---------------:|----------------:|------------------:|----------------:|------------------------:|
| app_or_account        |               28 |              0 |               1 |                 1 |               0 |                       0 |
| food_quality          |                1 |             28 |               0 |                 0 |               0 |                       1 |
| late_delivery         |                1 |              0 |              29 |                 0 |               0 |                       0 |
| payment_failure       |                0 |              0 |               0 |                30 |               0 |                       0 |
| refund_status         |                1 |              0 |               0 |                 1 |              27 |                       1 |
| wrong_or_missing_item |                0 |              0 |               1 |                 0 |               0 |                      29 |

Macro-F1: 0.9500

## C5 - Sentence Embeddings and PyTorch

- Embedding shape: (900, 384)
- Architecture: 384 -> 128 -> 6.
- ReLU activation and dropout of 0.2 to reduce overfitting.
- Adam optimizer with learning rate 0.005.
- CrossEntropyLoss uses raw logits and integer labels.
- Training epochs: 100.
- Evaluation mode with no gradient updates.

### Training loss

|    |    Epoch |   Loss |
|---:|---------:|-------:|
|  0 |  10.0000 | 1.0835 |
|  1 |  20.0000 | 0.2997 |
|  2 |  30.0000 | 0.1321 |
|  3 |  40.0000 | 0.0712 |
|  4 |  50.0000 | 0.0465 |
|  5 |  60.0000 | 0.0293 |
|  6 |  70.0000 | 0.0213 |
|  7 |  80.0000 | 0.0211 |
|  8 |  90.0000 | 0.0166 |
|  9 | 100.0000 | 0.0131 |

|                       |   precision |   recall |   f1-score |   support |
|:----------------------|------------:|---------:|-----------:|----------:|
| app_or_account        |      0.9355 |   0.9667 |     0.9508 |   30.0000 |
| food_quality          |      1.0000 |   0.9667 |     0.9831 |   30.0000 |
| late_delivery         |      1.0000 |   0.9667 |     0.9831 |   30.0000 |
| payment_failure       |      0.9677 |   1.0000 |     0.9836 |   30.0000 |
| refund_status         |      0.9667 |   0.9667 |     0.9667 |   30.0000 |
| wrong_or_missing_item |      1.0000 |   1.0000 |     1.0000 |   30.0000 |
| accuracy              |      0.9778 |   0.9778 |     0.9778 |    0.9778 |
| macro avg             |      0.9783 |   0.9778 |     0.9779 |  180.0000 |
| weighted avg          |      0.9783 |   0.9778 |     0.9779 |  180.0000 |

### Confusion matrix

|                       |   app_or_account |   food_quality |   late_delivery |   payment_failure |   refund_status |   wrong_or_missing_item |
|:----------------------|-----------------:|---------------:|----------------:|------------------:|----------------:|------------------------:|
| app_or_account        |               29 |              0 |               0 |                 1 |               0 |                       0 |
| food_quality          |                0 |             29 |               0 |                 0 |               1 |                       0 |
| late_delivery         |                1 |              0 |              29 |                 0 |               0 |                       0 |
| payment_failure       |                0 |              0 |               0 |                30 |               0 |                       0 |
| refund_status         |                1 |              0 |               0 |                 0 |              29 |                       0 |
| wrong_or_missing_item |                0 |              0 |               0 |                 0 |               0 |                      30 |

Macro-F1: 0.9779

- Training macro-F1: 1.0000
- Test macro-F1: 0.9779
- Train-test gap: 0.0221
Training loss changed from 1.0835 to 0.0131, showing the model's training progress.
The train-test gap shows limited evidence of overfitting.

## C6 - Model Comparison and Error Analysis

|                       |   TF-IDF |    MLP |
|:----------------------|---------:|-------:|
| app_or_account        |   0.9180 | 0.9508 |
| food_quality          |   0.9655 | 0.9831 |
| late_delivery         |   0.9508 | 0.9831 |
| payment_failure       |   0.9677 | 0.9836 |
| refund_status         |   0.9474 | 0.9667 |
| wrong_or_missing_item |   0.9508 | 1.0000 |
| Macro-F1              |   0.9500 | 0.9779 |

|    | Classifier   | Ticket                                                                                                                                                       | Actual         | Predicted             | Likely cause                    |
|---:|:-------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------|:---------------|:----------------------|:--------------------------------|
|  0 | MLP          | cancelled my order last week and the money has not returned, also the app crashes every time I open the cart, thanks order #ORD000755 @support #worstservice | refund_status  | app_or_account        | Secondary distracting complaint |
|  1 | MLP          | The food was cold and tasted stale when it arrived, also i was promised a refund but nothing has come back to my account, this is urgent!!!                  | food_quality   | refund_status         | Secondary distracting complaint |
|  2 | MLP          | the delivery partner is taking forever and the tracker is stuck, also the promo code field does not load and the screen goes blank                           | late_delivery  | app_or_account        | Secondary distracting complaint |
|  3 | MLP          | unable to update my delivery address in the application, also the wallet payment did not go through yet money is gone order #ORD001761                       | app_or_account | payment_failure       | Secondary distracting complaint |
|  4 | TF-IDF       | Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side, this is urgent!!!                    | refund_status  | wrong_or_missing_item | Secondary distracting complaint |

- Selected classifier: MLP.
- Selected using the highest test macro-F1.
- Test-based selection requires independent future validation.