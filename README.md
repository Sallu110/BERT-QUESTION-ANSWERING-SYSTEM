# BERT-QUESTION-ANSWERING-SYSTEM

## 1. Install all required dependencies

```python
!pip install -q simpletransformers
```python

```
## 2 Imports and logging setup
```python
import os
import json
import logging
import torch
from simpletransformers.question_answering import QuestionAnsweringModel
Set up basic logging for deeper understanding of training

logging.basicConfig(level=logging.INFO)
transformers_logger = logging.getLogger("transformers")
transformers_logger.setLevel(logging.WARNING)

print("Using CUDA:", torch.cuda.is_available())
```python

```
## Create a data directory
```python

os.makedirs("data", exist_ok=True)

### Download SQuAD v1.1 train and dev sets

!wget -q -O data/train-v1.1.json https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v1.1.json
!wget -q -O data/dev-v1.1.json   https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json

print("Files in data/:", os.listdir("data"))

```python
```
## Convert the SQuAD JSON dataset into the format required by SimpleTransformers
```python
import json

def convert_squad_for_simpletransformers(input_path, output_path):
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    converted = []

    for article in data["data"]:
        for paragraph in article["paragraphs"]:
            context = paragraph["context"]

            # Each context can appear multiple times (once per question)
            for qa in paragraph["qas"]:
                answers = qa.get("answers", [])

                # SQuAD v1.1  all questions have at least 1 answer
                # But we handle empty lists to avoid breaking
                if len(answers) == 0:
                    answers = [{"text": "", "answer_start": -1}]

                entry = {
                    "context": context,
                    "qas": [{
                        "id": qa["id"],
                        "question": qa["question"],
                        "is_impossible": False,
                        "answers": answers
                    }]
                }

                converted.append(entry)

    # Save output
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(converted, f, indent=2, ensure_ascii=False)

    print("Saved:", output_path)
```python
```
## giving data file paths and apply created function
```python
convert_squad_for_simpletransformers(
    "data/train-v1.1.json",
    "data/train_simple.json"
)

convert_squad_for_simpletransformers(
    "data/dev-v1.1.json",
    "data/dev_simple.json"
)
```python
```
## Checking training data for understanding the structure of data
```python
import json

with open("data/train_simple.json", "r", encoding="utf-8") as f:
    data = json.load(f)

print("Total examples:", len(data))
print("Keys:", data[0].keys())
print("\nFirst example:\n", data[0])

sample = data[0]

print("Context:", sample["context"][:200], "...")
print("Question:", sample["qas"][0]["question"])
print("Answer(s):", sample["qas"][0]["answers"])
``

## Checking testing data for understanding the structure of data
``
### import json
from pprint import pprint

def inspect_squad_file(path, n=1):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    print(f"\nLoaded: {path}")
    print("Total examples:", len(data))

    for i in range(n):
        print(f"\n--- Example {i+1} ---")
        pprint(data[i])
inspect_squad_file("data/dev_simple.json", n=1)

```python
```

## Data preprocessing 
```python
import json
from collections import Counter

### This function checks if the SQuAD data is valid and reports common problems
def validate_squad_simple(path, max_errors=20):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

### Counters for different types of issues
    n = len(data)
    empty_answer_count = 0
    bad_start_count = 0
    mismatch_count = 0
    duplicate_answer_examples = 0
    examples_with_multiple_answers = 0

    sample_mismatches = []

### Go through each example in the dataset
    for i, ex in enumerate(data):
        ctx = ex.get("context", "")
        qas = ex.get("qas", [])

        # If no QAs exist, count as empty
        if not qas:
            empty_answer_count += 1
            continue
### Check each QA pair
        for qa in qas:
            answers = qa.get("answers", [])
            if len(answers) == 0:
                empty_answer_count += 1

            # count multiple answers
            if len(answers) > 1:
                examples_with_multiple_answers += 1

            # detect duplicate identical answers
            texts = [a.get("text","") for a in answers]
            if len(texts) != len(set(texts)):
                duplicate_answer_examples += 1

            for a in answers:
                s = a.get("answer_start", None)
                t = a.get("text", "")
                if s is None or not isinstance(s, int):
                    bad_start_count += 1
                    if len(sample_mismatches) < max_errors:
                        sample_mismatches.append(("bad_start", i, qa.get("id"), s, t))
                    continue
                if s < 0 or s >= len(ctx):
                    bad_start_count += 1
                    if len(sample_mismatches) < max_errors:
                        sample_mismatches.append(("out_of_range", i, qa.get("id"), s, t))
                    continue
                # check substring match
                extracted = ctx[s:s+len(t)]
                if extracted != t:
                    mismatch_count += 1
                    if len(sample_mismatches) < max_errors:
                        sample_mismatches.append(("mismatch", i, qa.get("id"), s, t, extracted))

    print(f"File: {path}")
    print(f"Total examples: {n}")
    print("Empty-answer QAs:", empty_answer_count)
    print("Bad/out-of-range answer_start:", bad_start_count)
    print("Answer text mismatches:", mismatch_count)
    print("Examples with multiple answers:", examples_with_multiple_answers)
    print("Examples with duplicate identical answers:", duplicate_answer_examples)
    if sample_mismatches:
        print("\nSample problems (up to max):")
        for m in sample_mismatches:
            print(m)

### Example usage

validate_squad_simple("data/train_simple.json")
print("\n")
print("Checking validation data which is dev_data")
validate_squad_simple("data/dev_simple.json")
```python

```

<img width="568" height="395" alt="image" src="https://github.com/user-attachments/assets/0a74e072-cc31-47f7-ba26-e4353802e904" />

``
## Original answers preserve for classification

### Saving original answer from test data(dev_data) into the (original_dev_data) variable for later misclassification example matching
```python
import json

with open("data/dev_simple.json", "r", encoding="utf-8") as f:
    original_dev_data = json.load(f)
original_dev_answers = {}

for ex in original_dev_data:  # ex is one example with context + qas
    for qa in ex["qas"]:
        qid = qa["id"]
        # Keep all non-empty answers
        answers = [a["text"] for a in qa["answers"] if a["text"].strip() != ""]
        original_dev_answers[qid] = answers


## Check first 5 question IDs
for ex in original_dev_data[:5]:
    for qa in ex["qas"]:
        qid = qa["id"]
        print("Question ID:", qid)
        print("Question:", qa["question"])
        print("Answers:", original_dev_answers[qid])
        print("----")
```python
```
<img width="1343" height="452" alt="image" src="https://github.com/user-attachments/assets/7a8b63df-b2f6-4b16-a79d-9a1b984fa28d" />

## Create dev data for prediction: it includes only context and question
```python
dev_data_for_pred = []

for ex in original_dev_data:
    context = ex["context"]
    qas = []
    for qa in ex["qas"]:
        qas.append({
            "id": qa["id"],
            "question": qa["question"]
            # No "answers" key here
        })
    dev_data_for_pred.append({
        "context": context,
        "qas": qas
    })

## Check first example
print(json.dumps(dev_data_for_pred[0], indent=2))
```python
```
<img width="1557" height="237" alt="image" src="https://github.com/user-attachments/assets/86ca2110-8c79-4467-b957-2617fe2b58b3" />



## Load full train and dev datasets
```python
### import json
with open("data/train_simple.json", "r", encoding="utf-8") as f:
    train_data = json.load(f)   # full train data

dev_data = dev_data_for_pred  # dev data for prediction (context and question only)
```python
```
## Bert Model training 
```python
import torch
from simpletransformers.question_answering import QuestionAnsweringModel

### Set model settings (hyperparameters)

model_args = {
    "learning_rate": 2e-5,          # safe & stable LR
    "num_train_epochs": 2,          # <-- ONLY 2 EPOCHS
    "max_seq_length": 384,
    "doc_stride": 128,
    "train_batch_size": 8,
    "eval_batch_size": 8,
    "n_best_size": 20,
    "max_answer_length": 30,
    "overwrite_output_dir": True,
    "reprocess_input_data": True,
    "do_lower_case": True,
    "fp16": True,                  # avoid instability
    "warmup_ratio": 0.1,            # stabilizes early steps
    "output_dir": "outputs/bert-squad",
    "best_model_dir": "outputs/bert-squad/best_model",
}


### Create the BERT QA model

qa_model = QuestionAnsweringModel(
    "bert",
    "bert-base-uncased",
    args=model_args,
    use_cuda=torch.cuda.is_available()
)

print("Device being used:", "GPU" if torch.cuda.is_available() else "CPU")

### Train the model for 2 epochs

qa_model.train_model(train_data)

```python
```
## Model Evaluation 
```python

### 5. Evaluate the model
###  we will use original_dev_data for our model evaluation as it needs ground thruth answers to campare with predictions

results, texts = qa_model.eval_model(original_dev_data)

print("\nEvaluation results:")
print(results)
```python
```
<img width="873" height="67" alt="image" src="https://github.com/user-attachments/assets/bdbf5fa8-aaf2-4d5c-8af7-7153a087a053" />

```python
```
## More detail evaluation 
```python
### Evaluation results from the model
results = {
    "correct": 4955,
    "similar": 4232,
    "incorrect": 1383,
    "eval_loss": -7.796217712177122
}

### Extract values
correct = results["correct"]
similar = results["similar"]
incorrect = results["incorrect"]

### Total examples in dev data
total = correct + similar + incorrect

### Calculate percentages

good_predictions_percent = ((correct + similar) / total) * 100
incorrect_percent = (incorrect / total) * 100

### Print results clearly (student-friendly)

print(f"Total Questions Evaluated: {total}")

print(f"Correct + Similar: {good_predictions_percent:.2f}%")
print(f"Incorrect Predictions: {incorrect_percent:.2f}%")
print(f"Evaluation Loss: {results['eval_loss']:.4f}")
```python
```
<img width="478" height="123" alt="image" src="https://github.com/user-attachments/assets/159c85bd-4cb4-4b5e-a44d-5b801740089e" />

## Asking question 

```python
custom_context = (
    "Natural Language Processing (NLP) is a field of Artificial Intelligence that focuses "
    "on enabling computers to understand and generate human language."
)

to_predict = [
    {
        "context": custom_context,
        "qas": [
            {"id": "demo-1", "question": "What does NLP focus on?"},
            {"id": "demo-2", "question": "NLP is a subfield of what broader area?"},
        ],
    }
]

### Get predictions
predictions, raw_outputs = qa_model.predict(to_predict)

### Representing top answers
print("Predictions:\n")
for pred in predictions:
    top_answer = pred['answer'][0] if isinstance(pred['answer'], list) else pred['answer']
    print(f"QID: {pred['id']}")
    print(f"Answer: {top_answer}\n")
```python
```
<img width="952" height="203" alt="image" src="https://github.com/user-attachments/assets/dbc8ba79-92ce-4a63-99a3-08cb45288e6c" />


## Misclassified examples 

```python
### Get predictions on dev data (which stores context and question only)
predictions, _ = qa_model.predict(dev_data)

### List to store misclassified examples
misclassified = []

for ex in dev_data:
    context = ex["context"]
    for qa in ex["qas"]:
        qid = qa["id"]

        ### As we have original answers in (original_dev_answers) so we are extracting these true answers and save into (true_asnwers) variable
        true_answers = original_dev_answers.get(qid, [])

        ### Get predicted answer for this question
        pred_answer = None
        for p in predictions:
            if p["id"] == qid:
                # Extract top prediction if list, else use as is
                pred_answer = p['answer'][0] if isinstance(p['answer'], list) else p['answer']
                break

        ### If predicted answer does NOT match any true answer then misclassified
        if pred_answer is not None and pred_answer not in true_answers:
            misclassified.append({
                "context": context,
                "question": qa["question"],
                "true_answers": true_answers,
                "predicted": pred_answer
            })

### Print total misclassified examples
print("Total misclassified examples:", len(misclassified))

### Print first 10 misclassified examples

for i, ex in enumerate(misclassified[:10]):
    print(f"\nExample {i+1}")
    print("Context:", ex["context"][:200], "...")
    print("Question:", ex["question"])
    print("True Answer(s):", ex["true_answers"])
    print("Predicted Answer:", ex["predicted"])

```python
```

<img width="1487" height="643" alt="image" src="https://github.com/user-attachments/assets/ce5776cf-02c0-4eec-9823-66070e92dd23" />

<img width="1552" height="647" alt="image" src="https://github.com/user-attachments/assets/8e0e576d-bed0-4938-bf46-c48039d6b16e" />




