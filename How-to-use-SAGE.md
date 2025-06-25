Before you use `SAGE`, you have to make sure that the following two steps are taken place:

- `SAGE_ENV` environment is activated;
- Add `environment variables` using the following `python code` before using `SAGE`：

```
  import os
  ENVpath = "your path of SAGE_ENV"  
  os.environ['R_HOME'] = f'{ENVpath}/lib/R'
  os.environ['R_USER'] = f'{ENVpath}/lib/python3.12.5/site-packages/rpy2'
```

