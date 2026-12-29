# Restore the activity model

Keep the supplied JSON files byte-for-byte. Copy the project owner's verified local files into this directory:

| File | Bytes | SHA-256 |
|---|---:|---|
| model.safetensors | 1215520848 | 9f4f6e7db2d9fd65b6d869f3ce9784a741eb5e82661d3b850e9fbe123cccf6b7 |
| head.safetensors | 41324 | 47b26961341a15dbe3fc4aec41bd662a4daa9310842421882c66bd0b113d38f5 |

Verify with the local Python environment: `.venv/Scripts/python.exe -m src.activity_model`. The exact class order and configuration are enforced. Without the backbone, incident classification is unavailable. The detector still works. Without the tuned head, a verified backbone alone uses its original classifier; that is not the owner's tuned result.
