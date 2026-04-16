from torch.utils.data import Dataset
import torch
import json
import random
import os
from datasets import load_dataset, Features, Value
os.environ["TOKENIZERS_PARALLELISM"] = "false"

class PretrainDataset(Dataset):
    def __init__(self, data_path, tokenizer, max_length=512):
        super().__init__()
        self.tokenizer = tokenizer
        self.examples = load_dataset('json', data_files=data_path, split='train')
        self.max_length = max_length

    def __len__(self):
        return len(self.examples)
    
    def __getitem__(self, index):
        example = self.examples[index]
        tokens = self.tokenizer(str(example["text"]), add_special_tokens=False, max_length=self.max_length-2, truncation=True).input_ids
        tokens = [self.tokenizer.bos_token_id] + tokens + [self.tokenizer.eos_token_id]
        input_ids = tokens + [self.tokenizer.pad_token_id] * (self.max_length - len(tokens))
        input_ids = torch.tensor(input_ids, dtype=torch.long)
        label = input_ids.clone()
        label[input_ids == self.tokenizer.pad_token_id] = -100
        return input_ids, label
    


if __name__ == "__main__":
    pass
