# Training on Kaggle

See the chat for the full walkthrough. Short version:

PC (Godot):
 1. Run training/train.tscn in the editor once (README_TRAINING.md) to confirm it works.
 2. Project Settings -> Application -> Run -> Main Scene = res://training/train.tscn
 3. Editor -> Manage Export Templates -> Download and Install
 4. Project -> Export -> Add -> Linux (x86_64), turn ON "Embed PCK", Export Project as hockey_train.x86_64
 5. Set Main Scene back to res://main3d.tscn

Kaggle:
 1. Verify phone (needed for Internet), create a Dataset with hockey_train.x86_64 (name: hockey-build)
 2. New Notebook -> File -> Upload Notebook -> hockey_kaggle_train.ipynb
 3. Add Input = your dataset; Accelerator = None; Internet = On
 4. Run the cells one by one, then Save Version -> Save & Run All for the long run
 5. Download checkpoints from the Output tab
