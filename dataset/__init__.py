from torch.utils.data import Dataset, DataLoader
def get_dataloader(dataset, batch_size):
    if dataset.is_train:
        return DataLoader(dataset, pin_memory=True, num_workers=8, batch_size=batch_size, persistent_workers=True, shuffle=True)
    else:
        return DataLoader(dataset, pin_memory=True, num_workers=8, batch_size=batch_size, persistent_workers=True, shuffle=False)