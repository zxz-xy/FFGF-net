import torch.nn as nn
from tqdm.auto import tqdm
from typing import Dict, List, Tuple
from torchmetrics import Precision, Recall, F1Score, ConfusionMatrix
import torch
from model import save_model


def train_step(model: nn.Module,
               dataloader: torch.utils.data.DataLoader,
               loss_fn: [torch.nn.Module],
               optimizer: torch.optim.Optimizer, pbar: tqdm, best_acc: float, val_acc:float) -> Tuple[float, float, str]:
    """Trains a PyTorch model for a single epoch.

    Turns a target PyTorch model to training mode and then
    runs through all of the required training steps (forward
    pass, loss calculation, optimizer step).

    Args:
      model: A PyTorch model to be trained.
      dataloader: A DataLoader instance for the model to be trained on.
      loss_fn: A PyTorch loss function to minimize.
      optimizer: A PyTorch optimizer to help minimize the loss function.
      device: A target device to compute on (e.g. "cuda" or "cpu").

    Returns:
      A tuple of training loss and training accuracy metrics.
      In the form (train_loss, train_accuracy). For example:

      (0.1112, 0.8743)
    """
    # Put model in train mode
    model.train()

    # Setup train loss and train accuracy values
    train_loss, train_acc = 0, 0

    bi = ''
    # Loop through data loader data batches
    for batch, (X, y) in enumerate(dataloader):
        # Send data to target device
        X, y = X.cuda(), y.cuda()

        # 1. Forward pass
        y_pred, feature_matrix = model(X)

        # 2. Calculate  and accumulate loss
        loss = loss_fn(y_pred, y)

        train_loss += loss.item()

        # 3. Optimizer zero grad
        optimizer.zero_grad()

        # 4. Loss backward
        loss.backward()

        # 5. Optimizer step
        optimizer.step()

        # Calculate and accumulate accuracy metric across all batches
        y_pred_class = torch.argmax(torch.softmax(y_pred, dim=1), dim=1)
        train_acc += (y_pred_class == y).sum().item() / len(y_pred)
        bi = 'train acc: {:.3f} train loss: {:.3f} val acc: {:.3f} best acc: {:.3f} lr:{} training progress: {:.2f}'.format(train_acc / (batch + 1), train_loss / (batch + 1), val_acc, best_acc, optimizer.param_groups[0]['lr'], (batch + 1) / len(dataloader))
        pbar.set_postfix_str(bi)
        # break

    # Adjust metrics to get average loss and accuracy per batch
    train_loss = train_loss / len(dataloader)
    train_acc = train_acc / len(dataloader)
    return train_loss, train_acc, bi


def val_step(model: torch.nn.Module,
             dataloader: torch.utils.data.DataLoader,
             loss_fn: [torch.nn.Module], pbar: tqdm, bi: str) -> Tuple[float, float]:
    # Put model in eval mode
    model.eval()

    # Setup val loss and val accuracy values
    val_loss, val_acc = 0, 0

    # Turn on inference context manager
    with torch.inference_mode():
        # Loop through DataLoader batches
        for batch, (X, y) in enumerate(dataloader):
            # Send data to target device
            X, y = X.cuda(), y.cuda()

            # 1. Forward pass
            val_pred_logits, feature_matrix = model(X)

            # 2. Calculate and accumulate loss
            loss = loss_fn(val_pred_logits, y)

            val_loss += loss.item()

            # Calculate and accumulate accuracy
            val_pred_labels = val_pred_logits.argmax(dim=1)
            val_acc += ((val_pred_labels == y).sum().item() / len(val_pred_labels))
            pbar.set_postfix_str('{} val acc: {:.3f} val loss: {:.3f} validating progress: {:.2f}'.format(bi, val_acc / (batch + 1), val_loss / (batch + 1), (batch + 1) / len(dataloader)))
            # break


    # Adjust metrics to get average loss and accuracy per batch
    val_loss = val_loss / len(dataloader)
    val_acc = val_acc / len(dataloader)
    return val_loss, val_acc


def eval_model(model: torch.nn.Module,
               dataloader: torch.utils.data.DataLoader,
               loss_fn: torch.nn.Module,
               num_classes: int):
    test_acc, test_loss = 0, 0
    model.eval()

    # Setup test loss and test accuracy values
    results = {"test_loss": [],
               "test_acc": [],
               "test_precision": [],
               "test_recall": [],
               "test_f1_score": [],
               "test_confusion_matrix": []}

    precision_metric = Precision(num_classes=num_classes, task="multiclass",average='macro').cuda()
    recall_metric = Recall(num_classes=num_classes, task="multiclass",average='macro').cuda()
    f1_score_metric = F1Score(num_classes=num_classes, task="multiclass",average='macro').cuda()
    confusion_matrix = ConfusionMatrix(num_classes=num_classes, task="multiclass").cuda()

    # Turn on inference context manager
    with torch.inference_mode():
        # Loop through DataLoader batches
        for batch, (X, y) in tqdm(enumerate(dataloader)):
            # Send data to target device
            X, y = X.cuda(), y.cuda()

            # 1. Forward pass
            test_pred_logits, feature_matrix = model(X)

            # 2. Calculate and accumulate loss
            loss = loss_fn(test_pred_logits, y)
            test_loss += loss.item()

            # Calculate and accumulate accuracy
            test_pred_labels = test_pred_logits.argmax(dim=1)
            test_acc += ((test_pred_labels == y).sum().item() / len(test_pred_labels))

            precision_metric(test_pred_labels, y)
            recall_metric(test_pred_labels, y)
            f1_score_metric(test_pred_labels, y)
            confusion_matrix(test_pred_labels, y)

    # Adjust metrics to get average loss and accuracy per batch
    test_loss = test_loss / len(dataloader)
    test_acc = test_acc / len(dataloader)

    final_precision = precision_metric.compute()
    final_recall = recall_metric.compute()
    final_f1 = f1_score_metric.compute()
    final_confusion_matrix = confusion_matrix.compute()

    results["test_loss"].append(test_loss)
    results["test_acc"].append(test_acc)
    results["test_precision"].append(final_precision)
    results["test_recall"].append(final_recall)
    results["test_f1_score"].append(final_f1)
    results["test_confusion_matrix"].append(final_confusion_matrix)

    return results


def train(model: torch.nn.Module,
          train_dataloader: torch.utils.data.DataLoader,
          val_dataloader: torch.utils.data.DataLoader,
          optimizer: torch.optim.Optimizer,
          scheduler: torch.optim.lr_scheduler,
          loss_fn: [torch.nn.Module],
          epochs: int,
          model_name: str,
          model_saving_dir: str) -> Dict[str, List]:
    # Create empty results dictionary
    results = {"train_loss": [],
               "train_acc": [],
               "val_loss": [],
               "val_acc": [],
               }

    # Loop through training and testing steps for a number of epochs
    pbar = tqdm(range(epochs))
    best_acc, val_acc = 0.0, 0.0
    for epoch in pbar:
        train_loss, train_acc, bi = train_step(model=model, dataloader=train_dataloader, loss_fn=loss_fn,
                                           optimizer=optimizer, pbar=pbar, best_acc=best_acc, val_acc=val_acc)
        scheduler.step()

        results["train_loss"].append(train_loss)
        results["train_acc"].append(train_acc)

        val_loss, val_acc = val_step(model=model,
                                         dataloader=val_dataloader,
                                         loss_fn=loss_fn, pbar=pbar, bi=bi)

        results["val_loss"].append(val_loss)
        results["val_acc"].append(val_acc)
        if val_acc > best_acc:
            best_acc = val_acc
            save_model(model=model,
                       target_dir=model_saving_dir,
                       model_name=f"best_{model_name}.pth")
        if (epoch + 1) % 10 == 0:
            save_model(model=model,
                       target_dir=model_saving_dir,
                       model_name=f"last_{model_name}.pth")

    return results
