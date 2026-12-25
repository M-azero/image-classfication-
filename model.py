"""
Cats vs dogs image classification with transfer learning.

Follows the PyTorch "Transfer Learning for Computer Vision" tutorial --
specifically its SECOND approach, "ConvNet as a fixed feature extractor".

THE DATA
    cat-dog/
        train/  cats/ 279   dogs/ 278      (one folder per class)

    Only train/ is used here: 80% trains the head, 20% validates it.
    There is no test pass -- run predict.py to see the saved model label
    real images.

    Real photographs: sizes run from 133x133 up to 4735x4272, and aspect
    ratios from 0.57 to 3.59. Nothing is a fixed size, which is why the
    transforms below crop and resize instead of assuming anything.

HOW MUCH TO FREEZE  (see UNFREEZE_LAST below)
    557 images against 11 million weights is a losing fight if you train all
    of them. Two settings are worth knowing, both measured on this data:

        UNFREEZE_LAST = 0   train only the new 2-class head, 1,026 weights.
                            Nothing left to overfit.   valid loss ~0.088
        UNFREEZE_LAST = 1   also unfreeze layer4, 8.4M weights at lr=1e-5.
                            valid loss ~0.033, 110/111 correct.

    Unfreezing layer4 wins because the learning rate is 100x smaller, the
    BatchNorm statistics stay frozen, and the augmentation is strong. layer4
    holds the most task-specific features -- early layers already detect the
    edges and textures we need, but the last stage encodes "what kind of
    object is this", and that is what benefits from seeing cats and dogs.

Run:  python model.py
"""
# ^ The text between the triple quotes above is the MODULE DOCSTRING.
#   It is a plain string that Python stores in model.__doc__. It does not run
#   anything; it is documentation for humans (and for help(model)).
#
# WHAT THIS WHOLE FILE DOES, in one paragraph:
#   It takes ResNet-18, a network that was already trained by others on 1.2
#   million ImageNet photos (1000 classes), throws away its last layer, puts a
#   new 2-class layer (cats / dogs) in its place, and trains only a small part
#   of the network on our 557 photos. The best version seen during training is
#   saved to cat_dog_resnet18.pth, which predict.py later loads.
#   Reusing a network trained on a different task is called TRANSFER LEARNING.


# ===========================================================================
# IMPORTS
# ===========================================================================

# Path is a class from Python's standard library that represents a file or a
# folder path as an object instead of a plain string. Its big advantages:
#   - you join paths with "/" (Path("a") / "b" -> a\b on Windows, a/b on Linux)
#   - it has handy methods like .exists(), .name, .parent, .iterdir()
from pathlib import Path

# (empty line -- Python ignores it; it only groups the imports visually:
#  standard library first, third-party libraries second, which is the PEP 8
#  style convention.)

# torch is PyTorch itself. It gives us:
#   - Tensors: n-dimensional arrays (like NumPy arrays) that can live on the GPU
#   - autograd: automatic calculation of gradients (derivatives) for training
#   - torch.save / torch.load, random numbers, device handling, etc.
import torch

# torch.nn ("neural network") holds the building blocks of networks:
#   layers (nn.Linear, nn.Conv2d, ...), loss functions (nn.CrossEntropyLoss),
#   and nn.Module, the base class every model inherits from.
# "as nn" just gives it a short name so we can write nn.Linear.
import torch.nn as nn

# torch.optim holds the OPTIMIZERS: the algorithms that actually change the
# weights after each batch, using the gradients (SGD, Adam, AdamW, ...).
import torch.optim as optim

# lr_scheduler holds classes that change the LEARNING RATE while training runs,
# e.g. start with a bigger step size and make it smaller towards the end.
from torch.optim import lr_scheduler

# DataLoader: takes a dataset and serves it in BATCHES (groups of images),
#             can shuffle it, and can load images in parallel worker processes.
# Subset:     wraps a dataset and exposes only some of its items, chosen by a
#             list of indices. We use it to split train/ into train + valid.
from torch.utils.data import DataLoader, Subset

# torchvision is PyTorch's computer-vision library.
#   datasets   -> ready-made dataset classes; we use datasets.ImageFolder
#   models     -> famous architectures (ResNet, VGG, ...) + pretrained weights
#   transforms -> image preprocessing / augmentation steps (resize, crop, ...)
from torchvision import datasets, models, transforms


# ===========================================================================
# SETTINGS (constants). UPPER_CASE names are a Python convention meaning
# "this is a setting, do not change it while the program runs".
# ===========================================================================

# __file__ is a special variable holding the path of THIS script (model.py).
# Path(__file__).parent is the folder the script lives in, and "/ 'cat-dog'"
# joins the sub-folder name onto it. Result: <folder of model.py>\cat-dog
# Building the path from __file__ (instead of just "cat-dog") means the script
# finds its data no matter which folder you run it from.
DATA_DIR = Path(__file__).parent / "cat-dog"

# Where the trained weights will be saved. ".pth" is the usual extension for
# PyTorch files; it is a pickled Python dict (see torch.save further down).
CHECKPOINT = Path(__file__).parent / "cat_dog_resnet18.pth"

# How many images are processed together in one step. After each batch of 16
# the weights are updated once. Bigger batches = fewer, smoother updates but
# more GPU memory.
BATCH_SIZE = 16

# How many EPOCHS to train. One epoch = the model has seen every training image
# once. 30 epochs = every training image is seen 30 times (each time with a
# different random augmentation, see train_tf below).
EPOCHS = 30

# The fraction of train/ that is held back for VALIDATION: images the model is
# never trained on, used only to measure how well it generalises.
# 557 images * 0.2 = 111.4 -> 111 validation images, 446 training images.
VALID_FRACTION = 0.2    # 20% of train becomes validation (~111 images)

# How many of ResNet's 4 stages to unfreeze, counting back from the end.
#   0 = head only      1,026 trainable  (0.0%)   <- fixed feature extractor
#   1 = + layer4       8.4M             (75%)
#   2 = + layer3      10.5M             (94%)
#   3 = + layer2      11.0M             (98%)
# ("Freeze" = those weights are not allowed to change during training.
#  "Unfreeze" = they are allowed to learn. Used in main() below.)
UNFREEZE_LAST = 1

# Number of background PROCESSES the DataLoader starts to open, decode and
# augment images while the GPU is busy with the previous batch. 0 would mean
# "do it all in the main process", which is slower here.
NUM_WORKERS = 4         # some files are 4700px wide; decoding them is slow

# Pick where the maths runs.
#   torch.cuda.is_available() -> True if an NVIDIA GPU + CUDA drivers exist.
#   "cuda:0" = the first GPU,  "cpu" = the processor.
# The "A if condition else B" form is Python's one-line if/else (a
# conditional expression). torch.device(...) turns the string into a device
# object that .to(device) understands later.
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# cuDNN is NVIDIA's library of fast convolution code. With benchmark = True,
# on the first batch it tries several convolution algorithms, times them, and
# then keeps using the fastest one. That pays off because our input size never
# changes (always 16 x 3 x 224 x 224). Has no effect when running on the CPU.
torch.backends.cudnn.benchmark = True


# --- 1. data ---------------------------------------------------------------
# ResNet wants 224x224 input and ImageNet's normalization numbers -- the
# per-channel averages of the 1.2M photos it was pretrained on. They describe
# the MODEL, not this dataset: every pretrained weight was learned on input
# scaled this way, so we match it rather than our own photos' statistics.
#
# Measured on this data (UNFREEZE_LAST=1, 30 epochs):
#   with Normalize    valid loss 0.0328, 110/111
#   without           valid loss 0.0381, 109/111, and much slower to converge
#                     (epoch 1 train acc 0.59 vs 0.76)

# Two lists assigned in one line ("tuple unpacking"):
#   mean = [0.485, 0.456, 0.406]  -> average of the Red, Green, Blue channels
#   std  = [0.229, 0.224, 0.225]  -> standard deviation of R, G, B
# Normalize later computes, for every pixel and channel:
#   new_value = (old_value - mean) / std
# which shifts the pixel values to be centred around 0 with a spread of ~1,
# exactly like the images ResNet saw when it was pretrained.
mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

# RandomResizedCrop takes a random patch of the photo and resizes it to 224.
# It is the right tool here for two reasons: it accepts any input size, and
# the random patch IS the augmentation -- the model sees a different part of
# each photo every epoch.
#
# train_tf = the TRAINING transform. transforms.Compose([...]) chains several
# steps together: every image goes through the list top to bottom, and the
# output of one step is the input of the next. Because most steps are RANDOM,
# the same photo looks a bit different every epoch -> this is DATA
# AUGMENTATION, a way to get "more" training data for free and to fight
# overfitting (memorising the training photos instead of learning).
train_tf = transforms.Compose([
    # Picks a random rectangle covering 20%-70% of the photo's area (with a
    # random aspect ratio between 3:4 and 4:3, the default), cuts it out, and
    # resizes it to 224 x 224 pixels. Works on a PIL image.
    transforms.RandomResizedCrop(224, scale=(0.2, 0.7)),   # moderate zoom + patch
    # With probability 0.5 (the default) mirrors the image left <-> right.
    transforms.RandomHorizontalFlip(),                     # a mirrored cat is a cat
    # Rotates the image by a random angle between -5 and +5 degrees. The
    # corners that become empty are filled with black.
    transforms.RandomRotation(5),                         # slightly tilted camera
    # Randomly changes the colours:
    #   brightness=0.4 -> multiply brightness by a random factor in [0.6, 1.4]
    #   contrast=0.3   -> contrast factor in [0.7, 1.3]
    #   saturation=0.3 -> colour intensity factor in [0.7, 1.3]
    #   hue=0.03       -> rotate the colour wheel by up to +-3%  (small, so a
    #                     ginger cat does not turn blue)
    # The call is split over two lines only because it is long; Python allows
    # that freely inside brackets.
    transforms.ColorJitter(brightness=0.4, contrast=0.3,
                           saturation=0.3, hue=0.03),      # lighting varies
    # Converts the PIL image (height x width x 3 channels, integers 0..255)
    # into a PyTorch float tensor of shape [3, 224, 224] with values 0.0..1.0.
    # Channels come FIRST in PyTorch ("C, H, W").
    transforms.ToTensor(),
    # Applies (value - mean) / std per channel, using the ImageNet numbers
    # defined above. Must come after ToTensor because it works on tensors.
    transforms.Normalize(mean, std),
    # With probability 0.8, picks a random rectangle (2%-33% of the image
    # area by default) and sets all its pixels to 0. Works on tensors, which
    # is why it is placed after ToTensor/Normalize.
    transforms.RandomErasing(p=0.8),                       # hide a patch, so the
                                                           # model can't rely on
                                                           # one single feature
# The "])" closes the list "[" and the Compose( call.
])
# Note there is no RandomVerticalFlip. Augmentation must only make changes that
# could really happen -- photos of upside-down animals do not occur, so training
# on them would just waste capacity.

# For scoring we want the whole subject, centred, with no randomness.
# Resize(256) scales the SHORT side to 256 and keeps the aspect ratio, then
# CenterCrop takes the middle 224x224. Doing Resize((224, 224)) instead would
# squash a 3.59-ratio photo into a square and distort every animal in it.
#
# eval_tf = the EVALUATION transform (used for validation, and copied exactly
# into predict.py). No random steps at all, so the same photo always gives the
# same tensor and the validation score is fair and repeatable.
eval_tf = transforms.Compose([
    # One number -> the SHORTER side becomes 256 px, the other side is scaled
    # by the same factor (e.g. 1000x500 -> 512x256).
    transforms.Resize(256),
    # Cuts the central 224 x 224 square out of that resized image.
    transforms.CenterCrop(224),
    # PIL image -> float tensor [3, 224, 224] with values 0.0..1.0.
    transforms.ToTensor(),
    # Same ImageNet normalisation as in training -- it must always match.
    transforms.Normalize(mean, std),
# closes the list and the Compose( call
])

# This dataset has train/ and test/ but no validation split, so we carve one
# out of train. The folder is opened twice with different transforms and split
# by index -- otherwise the validation images would get the training
# augmentation, and the score we steer by would be meaningless.
#
# (ImageFolder opens every file as RGB, which quietly handles the single
# grayscale photo in the set.)
#
# datasets.ImageFolder(root, transform) is a class that:
#   1. looks inside `root` and treats every SUB-FOLDER as one class
#      (train/cats -> class "cats", train/dogs -> class "dogs");
#   2. builds a list .samples = [(file_path, class_index), ...] of every image;
#   3. when you ask for item i (dataset[i]) it opens that file with PIL,
#      converts it to RGB, runs the `transform` on it, and returns the pair
#      (image_tensor, class_index).
# Images are opened LAZILY -- only when an item is requested, not here.
# Both objects below list the SAME files in the SAME sorted order, so index i
# means the same photo in both; only the transform applied to it differs.
train_full = datasets.ImageFolder(DATA_DIR / "train", train_tf)
# Same folder, but every image will go through eval_tf (no augmentation).
valid_full = datasets.ImageFolder(DATA_DIR / "train", eval_tf)

# ImageFolder numbers classes by sorting the folder names A-Z: cats -> 0,
# dogs -> 1. Everything downstream depends on that exact order.
# .classes is a plain Python list of the folder names; position = label number.
classes = train_full.classes            # ['cats', 'dogs']



# len(train_full) = number of images (557). Times 0.2 = 111.4, and int(...)
# cuts off the decimals -> n_valid = 111 images go to validation.
n_valid = int(len(train_full) * VALID_FRACTION)
# torch.randperm(n) returns the numbers 0 .. n-1 in a random order, e.g.
# [304, 12, 551, 7, ...] -- a shuffled list of every image index.
# generator=torch.Generator().manual_seed(42) gives randperm its OWN random
# number generator, started from the fixed seed 42. Same seed -> same
# "random" order every run, so the train/valid split never changes between
# runs (and it does not disturb PyTorch's global random state).
# .tolist() turns the result from a tensor into a normal Python list of ints.
order = torch.randperm(len(train_full),
                       generator=torch.Generator().manual_seed(42)).tolist()

# A dict, because the training loop iterates "train" then "valid" and looks
# each one up by name. Note the two halves come from DIFFERENT datasets --
# train_full carries the augmentation, valid_full does not.
#
# order[n_valid:] = every index AFTER the first 111  -> 446 training images
# order[:n_valid] = the first 111 indices            -> 111 validation images
# Because both come from the same shuffled `order` list, no image can end up
# in both groups.
loaders = {
    # Subset(train_full, indices) = "train_full, but only these indices".
    # DataLoader(dataset, BATCH_SIZE, ...) then:
    #   - groups the images 16 at a time and STACKS them into one tensor
    #     x of shape [16, 3, 224, 224] and labels y of shape [16];
    #     (446 is not divisible by 16, so the last batch holds only 14)
    #   - shuffle=True  -> a new random order every epoch, so the batches are
    #                      different each time (helps training)
    #   - num_workers   -> how many worker processes load images in parallel
    #   - persistent_workers=True keeps those worker processes alive between
    #     epochs instead of killing and restarting them every epoch (faster).
    #     It is only allowed when num_workers > 0, so the expression
    #     NUM_WORKERS > 0 evaluates to True/False accordingly.
    "train": DataLoader(Subset(train_full, order[n_valid:]), BATCH_SIZE,
                        shuffle=True, num_workers=NUM_WORKERS,
                        persistent_workers=NUM_WORKERS > 0),
    # Same thing for validation, but shuffle=False: measuring does not need a
    # random order, and a fixed order keeps the results repeatable.
    "valid": DataLoader(Subset(valid_full, order[:n_valid]), BATCH_SIZE,
                        shuffle=False, num_workers=NUM_WORKERS,
                        persistent_workers=NUM_WORKERS > 0),
# closes the dict
}
# A DICT COMPREHENSION: builds a new dict by looping over loaders.items(),
# which yields ("train", its DataLoader) and ("valid", its DataLoader).
# dl.dataset is the Subset inside each DataLoader, and len() of it is the
# number of images. Result: {"train": 446, "valid": 111}.
# Used later to turn summed loss / correct counts into averages.
sizes = {name: len(dl.dataset) for name, dl in loaders.items()}


# --- 2. training loop ------------------------------------------------------
# Each epoch runs two phases: "train" updates the weights, "valid" only
# measures. Whenever validation loss improves we write the weights straight to
# disk, so the checkpoint always holds the best model, not the last one.

# FUNCTION train_model -- runs the whole training.
#   model     : the network (a torch nn.Module, here ResNet-18)
#   criterion : the loss function, measures how wrong the predictions are
#   optimizer : the object that updates the weights (AdamW)
#   scheduler : the object that lowers the learning rate over the epochs
#   epochs    : how many epochs; "=EPOCHS" makes it OPTIONAL with a default
#               of 30 if the caller does not pass it.
# It returns nothing; its results are the printed lines and the saved file.
def train_model(model, criterion, optimizer, scheduler, epochs=EPOCHS):
    # Records of the best epoch so far. best_loss starts at infinity, so the
    # very first validation loss is always "better" and gets saved.
    best_acc = 0.0
    best_loss = float("inf")
    best_epoch = 0

    # range(epochs) yields 0, 1, 2, ..., 29. `epoch` counts from 0, which is
    # why the prints below show epoch + 1 (human counting from 1).
    for epoch in range(epochs):
        # Will hold {"train": (loss, acc), "valid": (loss, acc)} for this epoch.
        stats = {}

        # First the training phase (learn), then the validation phase (measure).
        for phase in ["train", "valid"]:
            # eval() for BOTH phases, on purpose. Normally you would write
            #     model.train() if phase == "train" else model.eval()
            #
            # The only thing train() changes here is BatchNorm: it would
            # normalise by each batch's own statistics and drift the stored
            # ImageNet running averages towards our 446 augmented photos.
            # In batches of 16 those statistics are far too noisy to trust,
            # so we keep BN frozen everywhere.
            #
            # Any UNFROZEN stage still learns -- gradients flow through its
            # conv weights exactly as normal. Only the BN bookkeeping is off.
            # "Freeze BN, train the convs" is a standard small-data recipe,
            # and it is a large part of why UNFREEZE_LAST=1 works here.
            #
            # (Technically model.eval() just sets the flag .training = False on
            #  the model and every layer inside it. Layers such as BatchNorm and
            #  Dropout read that flag. It does NOT switch off gradients -- that
            #  is done separately by set_grad_enabled below.)
            model.eval()

            # Running totals over all batches of this phase.
            total_loss = 0.0
            total_correct = 0

            # Iterating over a DataLoader gives one batch at a time:
            #   x = images, tensor of shape [16, 3, 224, 224]
            #   y = true labels, tensor of shape [16] with values 0 (cat)/1 (dog)
            for x, y in loaders[phase]:
                # Copy both tensors to the GPU (or keep them on the CPU). The
                # model and its data must be on the same device. .to() returns
                # a NEW tensor, which is why the result is assigned back.
                x, y = x.to(device), y.to(device)
                # PyTorch ADDS new gradients onto old ones by default, so they
                # must be cleared before every batch or they would pile up from
                # previous batches. (Harmless in the valid phase.)
                optimizer.zero_grad()

                # gradients are only tracked during the training phase
                # set_grad_enabled(True/False) is a context manager ("with"
                # block). When False, PyTorch does not record the operations
                # needed for backward(), which saves memory and time.
                with torch.set_grad_enabled(phase == "train"):
                    # FORWARD PASS: run the batch through the network.
                    # model(x) calls model.forward(x) behind the scenes.
                    # out has shape [16, 2]: for each image, two raw scores
                    # (called LOGITS), one for "cats" and one for "dogs".
                    out = model(x)
                    # CrossEntropyLoss: turns the logits into probabilities
                    # (softmax), then takes -log(probability of the TRUE
                    # class), averaged over the batch. Confident and right ->
                    # near 0. Confident and wrong -> large. A single number.
                    loss = criterion(out, y)
                    # Only learn in the training phase.
                    if phase == "train":
                        # BACKWARD PASS (backpropagation): autograd computes,
                        # for every weight with requires_grad=True, how the
                        # loss would change if that weight changed a little
                        # (the gradient), and stores it in weight.grad.
                        loss.backward()
                        # The optimizer moves every trainable weight a small
                        # step in the direction that lowers the loss, using
                        # the gradients just computed.
                        optimizer.step()

                # loss.item() converts the 1-element tensor to a Python float.
                # The loss is the AVERAGE over the batch, so multiply by the
                # batch size (x.size(0) = number of images in this batch) to
                # get the SUM. That way the last, smaller batch counts correctly
                # when we divide by the total number of images later.
                total_loss += loss.item() * x.size(0)
                # out.argmax(1) -> for each image, the index (0 or 1) of the
                #                  larger score = the predicted class.
                # == y          -> tensor of True/False, one per image.
                # .sum()        -> counts the Trues (True counts as 1).
                # .item()       -> tensor -> plain Python int.
                total_correct += (out.argmax(1) == y).sum().item()

            # After a full training phase (one epoch), tell the scheduler an
            # epoch has passed so it lowers the learning rate a little.
            if phase == "train":
                scheduler.step()

            # Average loss per image and accuracy (fraction correct, 0..1) for
            # this phase, stored as a tuple under the phase's name.
            stats[phase] = (total_loss / sizes[phase], total_correct / sizes[phase])

        # Unpack the two tuples into four separate variables.
        train_loss, train_acc = stats["train"]
        valid_loss, valid_acc = stats["valid"]

        # CHECKPOINT: whenever validation improves, write the weights to disk
        # at once. Kill the run at any point and the best model so far is
        # already saved.
        #
        # "Improves" means LOWER LOSS -- not higher accuracy. With 111
        # validation images, accuracy can only take 112 values, so one lucky
        # borderline image is worth 0.9% and the number sits frozen for whole
        # runs. Selecting on it picks whichever epoch got luckiest, which is
        # usually an early, half-trained one.
        #
        # Loss is continuous. It keeps falling as the model grows more
        # confident about the images it already gets right, so it can tell
        # a converged head from a lucky one. That is the model we want.
        #
        # The class list rides along in the checkpoint so predict.py can never
        # disagree with training about which label is which.
        #
        # marker is the text added to the end of this epoch's printed line;
        # empty unless this epoch is a new best.
        marker = ""
        if valid_loss < best_loss:
            # Remember this epoch as the best (three assignments in one line).
            best_acc, best_loss, best_epoch = valid_acc, valid_loss, epoch + 1
            # torch.save(obj, path) pickles (serialises) any Python object to a
            # file. Here it is a dict holding:
            #   "model"      -> model.state_dict(): an ordered dict mapping every
            #                   layer's name (e.g. "layer4.0.conv1.weight") to
            #                   its weight tensor, plus BatchNorm's running
            #                   mean/var. This IS the trained model's knowledge.
            #   "classes"    -> ['cats', 'dogs'], so index -> name is known
            #   "epoch", "valid_acc", "valid_loss" -> info shown by predict.py
            # Saving overwrites the previous (worse) file.
            torch.save({"model": model.state_dict(),
                        "classes": classes,
                        "epoch": epoch + 1,
                        "valid_acc": valid_acc,
                        "valid_loss": valid_loss}, CHECKPOINT)
            marker = "   <- best, saved"

        # One summary line per epoch. f-strings (f"...") put the values of the
        # expressions in {} into the text. ":.4f" = show as a float with
        # 4 digits after the decimal point. The three strings sit next to each
        # other inside print( ), so Python glues them into one string.
        print(f"epoch {epoch + 1}/{epochs}  "
              f"train loss {train_loss:.4f} acc {train_acc:.4f}   |   "
              f"valid loss {valid_loss:.4f} acc {valid_acc:.4f}{marker}")

    # After all epochs: report the best one. "\n" = start with an empty line.
    # CHECKPOINT.name = just the file name, "cat_dog_resnet18.pth".
    print(f"\nbest epoch {best_epoch}:  valid loss {best_loss:.4f}  "
          f"acc {best_acc:.4f}   ->  {CHECKPOINT.name}")


# --- 3. run ----------------------------------------------------------------

# FUNCTION main -- builds the model, decides what may learn, creates the loss,
# optimizer and scheduler, and starts training. Takes no arguments.
def main():
    # print() with several arguments separates them with spaces.
    # e.g. "device: cuda:0 | classes: ['cats', 'dogs']"
    print("device:", device, "| classes:", classes)
    # e.g. "sizes: {'train': 446, 'valid': 111}"
    print("sizes:", sizes)

    # Build ResNet-18 (a Residual Network with 18 weighted layers) and load
    # the weights it learned on ImageNet. ResNet18_Weights.DEFAULT = the best
    # available pretrained weights. The first time, they are downloaded
    # (~45 MB) into the torch cache folder; after that they load from disk.
    # Its structure, from input to output:
    #   conv1 -> bn1 -> relu -> maxpool          (the "stem")
    #   layer1 -> layer2 -> layer3 -> layer4     (the 4 stages, 2 blocks each)
    #   avgpool                                  (512 feature maps -> 512 numbers)
    #   fc                                       (512 numbers -> 1000 ImageNet classes)
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

    # FREEZE everything. requires_grad = False means "never compute a gradient
    # for this weight", so nothing pretrained can change. ResNet becomes a
    # fixed function that turns a photo into 512 numbers.
    #
    # model.parameters() yields every weight tensor of every layer, one by one.
    for p in model.parameters():
        p.requires_grad = False

    # ...then thaw the last N stages back. The list is in reverse order, so
    # [:N] takes the last N stages of the network.
    # With UNFREEZE_LAST = 1 the slice is ["layer4"]; with 0 it is [] (empty),
    # so the loop body never runs.
    for stage in ["layer4", "layer3", "layer2", "layer1"][:UNFREEZE_LAST]:
        # getattr(model, "layer4") is the same as writing model.layer4, but
        # with the attribute name given as a string. Then every weight inside
        # that stage is switched back to trainable.
        for p in getattr(model, stage).parameters():
            p.requires_grad = True

    # Replace the head AFTER freezing. A brand-new layer always has
    # requires_grad = True, so this is the one part that still learns. Do it
    # the other way round and you freeze the new layer too, and nothing trains.
    #
    # model.fc.in_features = 512 (what the old head received).
    # nn.Linear(512, 2) is a fully-connected layer: each of the 2 outputs is a
    # weighted sum of the 512 inputs plus a bias:
    #   512 * 2 weights + 2 biases = 1,026 numbers, randomly initialised.
    # Assigning it to model.fc throws away the old 1000-class ImageNet head.
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    # Move all weights (and BatchNorm buffers) to the GPU/CPU chosen above.
    model = model.to(device)

    # Proof the freeze worked: anything but the head's 1,026 weights means the
    # freeze and the head swap happened in the wrong order.
    # (That exact 1,026 applies to UNFREEZE_LAST = 0. With UNFREEZE_LAST = 1
    #  the expected count is layer4 + head, about 8.4 million.)
    #
    # p.numel() = number of elements in a tensor (e.g. a [2, 512] weight has
    # 1024). sum(...) over a GENERATOR EXPRESSION adds them up -- first only
    # for the trainable weights, then for all of them.
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    # ":," prints thousands separators (8,394,754); ":.3f" = 3 decimals.
    print(f"trainable: {trainable:,} of {total:,} parameters "
          f"({100 * trainable / total:.3f}%)\n")

    # The loss function for classification into one of several classes. It is
    # a class, so we create one instance and call it later as
    # criterion(outputs, labels) inside train_model.
    criterion = nn.CrossEntropyLoss()

    # Hand the optimizer ONLY the new layer's parameters. Passing all of them
    # would still work (frozen weights never get a gradient, so they never
    # move), but this states the intent and skips 11M pointless entries.
    #
    # 1e-3 is fine for a fresh head with nothing pretrained at risk. The moment
    # a real stage is unfrozen it must drop to 1e-5, or one epoch destroys the
    # ImageNet features we came here for.
    #
    # lr = LEARNING RATE = how big a step each weight update takes.
    # 1e-3 = 0.001 and 1e-5 = 0.00001 (scientific notation).
    lr = 1e-3 if UNFREEZE_LAST == 0 else 1e-5
    # AdamW optimizer. The list comprehension picks out only the trainable
    # weights (with UNFREEZE_LAST = 1: layer4 + the new fc head).
    #   Adam: gives every weight its own adaptive step size, based on running
    #         averages of its past gradients -> fast, stable training.
    #   W   : "decoupled weight decay" -- every step also shrinks each weight
    #         a tiny bit towards 0 (weight_decay=0.01). This discourages huge
    #         weights and so reduces overfitting.
    optimizer = optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=lr, weight_decay=0.01)
    # Cosine annealing: over T_max = 30 scheduler steps (one per epoch), the
    # learning rate follows half a cosine curve, from lr smoothly down to ~0.
    # Big-ish steps early, tiny careful steps at the end.
    scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    # Start the training loop defined above (epochs uses its default, 30).
    train_model(model, criterion, optimizer, scheduler)
    print("run predict.py to see it label real images")


# __name__ is a special variable. It equals "__main__" only when this file is
# run directly (python model.py). If the file is IMPORTED by another file,
# __name__ is "model" and main() does not run.
# This guard is REQUIRED here on Windows: with NUM_WORKERS > 0 each DataLoader
# worker starts a new Python process that re-imports this file. The workers
# re-run the module-level code (settings, datasets) but, thanks to this guard,
# NOT main(). Without the guard each worker would try to start training (and
# more workers) itself, and Python stops that with a RuntimeError.
if __name__ == "__main__":
    main()
