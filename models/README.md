# Trained networks

57 networks with the same structure (1,777,895 parameters, half precision, 3.6 MB each).

| Folder | Files | Test people |
|---|---|---|
| `folds/` | `foldXX_seedY.pt`: 15 folds, 3 training repeats | the people of that fold. Together the 15 folds test everybody once |
| `one_model/` | `foldXX_seed0.pt`: 3 networks with different validation people | everybody outside the design group |
| `unseen/dalia`, `unseen/galaxy`, `unseen/ieee` | 3 networks each | the whole dataset, which was left out of training |

The default network of the package is `one_model/fold00_seed0.pt`.

Every file knows how it was made:

```python
from duobeat import DuoBeat

m = DuoBeat('models/folds/fold03_seed0.pt')
m.info['train_people'], m.info['val_people'], m.info['test_recordings']
m.scale        # the two numbers of the confidence
```

**Testing on a public dataset?** Use a network that has not seen your test people. `info['train_people']` and `info['val_people']` tell you who they are.

Licence: [CC BY-NC-SA 4.0](LICENSE.md).
