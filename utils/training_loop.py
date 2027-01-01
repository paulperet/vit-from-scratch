import torch
import torch.nn as nn
import torchvision
from torchvision.transforms import v2
from torch.utils.tensorboard import SummaryWriter

from datasets import load_dataset

from tqdm import tqdm

from models.vit import ViT
from utils.preprocessing import preprocess
from utils.transforms import transform

import time

def train(model, batch_size, epochs, dataset_name="benjamin-paine/imagenet-1k-256x256", output_file='model.pth', num_workers=0, debug=False, accumulation=1):

    print("Loading dataset")
    # Full ImageNet Dataset 256x256
    train_set = load_dataset(dataset_name, split="train").with_transform(transform)
    val_set = load_dataset(dataset_name, split="validation").with_transform(transform)

    print(f"Dataset size: {len(train_set) + len(val_set)}, Train: {len(train_set)}, Val: {len(val_set)}, Number of workers: {num_workers}")
    print(f"Batch size: {batch_size}, Accumulation: {accumulation}, Effective batch size: {batch_size * accumulation}")

    # Data loaders
    training_loader = torch.utils.data.DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    validation_loader = torch.utils.data.DataLoader(val_set, batch_size=batch_size, shuffle=True, num_workers=num_workers)

    if torch.cuda.is_available():
        device = "cuda"
        dtype = torch.float16
    elif torch.backends.mps.is_available():
        device = "mps"
        dtype = torch.bfloat16
    else:
        device = "cpu"
        dtype = torch.float16

    print(f"Device selected: {device}")

    # Model
    if model == "base":
        model = ViT.base().to(device)
    elif model == "large":
        model = ViT.large().to(device)
    elif model == "huge":
        model = ViT.huge().to(device)
    else:
        raise ValueError("Model not implemented")
    
    #if device == "cuda":
    #    model.compile()
    print(f"Model: {type(model).__name__}, Number of parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}\n")

    # Loss
    loss_fn = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.999), weight_decay=0.1)
    scaler = torch.amp.GradScaler(device=device)

    # Scheduler
    # Essential for transformer training stability, warmup for one epoch then cosine annealing
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[
            torch.optim.lr_scheduler.LinearLR(
                optimizer,
                start_factor=0.001,
                total_iters=len(training_loader)
            ),
            torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=len(training_loader) * (epochs - 1)
            )
        ],
        milestones=[len(training_loader)]
    )

    # Progress Bar
    progress_bar = tqdm(total=epochs)

    # Max val loss tracking for saving model
    max_val_loss = float("inf")

    # Log loss with tensorboard
    writer = SummaryWriter()

    # Training loop
    for epoch in range(epochs):

        # Running Loss
        running_loss = 0.0

        model.train()

        for i, data in enumerate(training_loader):
            if debug:
                start_batch_time = time.time()
            
            images, labels = preprocess(data)

            images = images.to(device)
            labels = labels.to(device)

            # Seems like dtype=float16 is unstable on mps, use bfloat16 instead
            with torch.amp.autocast(device_type=device, dtype=dtype):
                # Get direction from vector field at time t
                outputs = model(images)
                loss = loss_fn(outputs, labels)

            scaler.scale(loss).backward()

            # Update the model
            if (i + 1) % accumulation == 0:
                scaler.step(optimizer)
                scaler.update()

                # Zero gradients
                optimizer.zero_grad()

                if debug:
                    print(f"Batch loss: {loss.item()}, Time: {time.time() - start_batch_time}")

            # Step scheduler
            scheduler.step()

            if debug:
                print(scheduler.get_last_lr()[-1])

            running_loss += loss.item()

            # Metrics
            writer.add_scalar("Loss/train", running_loss / (i+1), i+epoch)
            writer.add_scalar("LR", scheduler.get_last_lr()[-1], i+epoch)
            writer.flush()

        # Validation loss
        running_val = 0.0

        model.eval()

        with torch.no_grad():
            for data in validation_loader:
                images, labels = preprocess(data)

                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)
                loss = loss_fn(outputs, labels)
                running_val += loss.item()


        # Epoch Loss
        progress_bar.set_description(f"Epoch {epoch} Train loss: {(running_loss / len(training_loader)):.4f}, Val loss: {(running_val / len(validation_loader)):.4f}")
        progress_bar.update(1)
        writer.add_scalar("Loss/train", running_loss / len(training_loader), epoch)
        writer.add_scalar("Loss/val", running_val / len(validation_loader), epoch)

        # Save Model
        if running_val < max_val_loss:
            torch.save(model, output_file)
            max_val_loss = running_val

    writer.flush()

if __name__ == "__main__":
    train(model='base', batch_size=32, epochs=1, debug=True, accumulation=128)