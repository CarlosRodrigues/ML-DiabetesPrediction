
from datasets import load_dataset

diabetes_dataset = load_dataset("GB2024/diabetes")
print(diabetes_dataset)
print(diabetes_dataset['train'].features)
