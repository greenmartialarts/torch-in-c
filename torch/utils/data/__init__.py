class Dataset:
    def __init__(self): pass
    def __getitem__(self, index): raise NotImplementedError
    def __len__(self): raise NotImplementedError

class DataLoader:
    def __init__(self, dataset, batch_size=1, shuffle=False):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle

    def __iter__(self):
        # Simplistic non-shuffled implementation
        for i in range(0, len(self.dataset), self.batch_size):
            yield [self.dataset[j] for j in range(i, min(i + self.batch_size, len(self.dataset)))]
