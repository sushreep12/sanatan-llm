from datasets import load_dataset

# Load your text file
dataset = load_dataset('text', data_files={'train': 'sanatan_text.txt'})

# Tokenize
def tokenize(batch):
    return tokenizer(batch['text'], truncation=True, padding='max_length', max_length=64)

tokenized_dataset = dataset.map(tokenize, batched=True, remove_columns=['text'])
