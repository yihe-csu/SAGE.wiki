Here, we present a re-analysis of **representative slice 151673** from the human dorsolateral prefrontal cortex (DLPFC) dataset. Maynard et al. manually annotated the cortical layers and white matter (WM) of the DLPFC based on morphological features and gene expression markers. The processed data can be accessed at the following link: ( ).

This tutorial demonstrates how to identify spatial domains in 10X Visium spatial transcriptomics data using our unsupervised model, **SAGE**. If you are interested in using the trained models provided in our paper, please visit the following link: ( ).

## Identify HSGs

## 1. Load SAGE and its dependent packages

```python
import os
import sys
import numpy as np
import pandas as pd
import torch
from sklearn import metrics
import matplotlib.pyplot as plt
import scanpy as sc
import importlib
sys.path.append(os.path.abspath("C://Users//heyi//Desktop/code_iteration/SAGE-main/"))
```

```python
import SAGE
print(SAGE.__version__)
print(SAGE.__author__)
print(SAGE.__email__)
```

```
1.1.8 
Yi He
heyi@stu.csust.edu.cn
```

## 2. Set up the working environment and import data

```python
# Run device, by default, the package is implemented on 'cpu'. We recommend using GPU.
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
# the location of R, which is necessary for mclust algorithm. Please replace the path below with local R installation path
os.environ['R_HOME'] = 'E:\\R-4.4.1'


Dataset_List=range(0,34)
i=15
Dataset = f'Data_{Dataset_List[i]}'

file_fold = 'E:\\Data\\SDMbench\\'


# Set directory (If you want to use additional data, please change the file path)
output_dir=f"E:/SAGE_workflow/{Dataset}"
output_process_dir = output_dir + "/process_data"
output_result_dir = output_dir + "/result_data"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)
if not os.path.exists(output_process_dir):
    os.makedirs(output_process_dir)
if not os.path.exists(output_result_dir):
    os.makedirs(output_result_dir)


# Read data from input_dir
adata=sc.read_h5ad(file_fold+f"\\{Dataset}.h5ad")
adata = adata[np.logical_not(adata.obs['Region'].isna())]#remove NAN
adata.var_names_make_unique()
adata.raw =adata.copy()
adata

AnnData object with n_obs × n_vars = 3611 × 33538
    obs: 'in_tissue', 'array_row', 'array_col', 'Region'
    var: 'gene_ids', 'feature_types', 'genome'
    uns: 'spatial'
    obsm: 'spatial'
```

## 3. Expression data preprocessing

```python
adata = adata.copy()
sc.pp.filter_genes(adata, min_cells=5)
sc.pp.filter_genes(adata, min_counts=5)
sc.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=3000)
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
sc.pp.pca(adata, n_comps=50, mask_var="highly_variable", svd_solver='arpack')
```

## 4. Multi-resolution Consensus Clustering

```python
#["leiden","mclust"]
con_method = "mclust"  
con_range = ( 3, 10 , 1)
con_use_rep = 'X_pca'
n_neig_coord=6
n_neig_feat =6
con_dim =25
con_radius=20
con_refine=True

SAGE.consensus_clustering(adata, 
                          method=con_method, 
                          resolution_range=con_range, 
                          n_neighbors=n_neig_feat, 
                          use_rep=con_use_rep, 
                          dims=con_dim, 
                          radius=con_radius, 
                          refinement=con_refine)
```

```
>>> Starting mclust clustering...
Running mclust clustering:   0%|                                                                 | 0/7 [00:00<?, ?it/s]R[write to console]:                    __           __ 
   ____ ___  _____/ /_  _______/ /_
  / __ `__ \/ ___/ / / / / ___/ __/
 / / / / / / /__/ / /_/ (__  ) /_  
/_/ /_/ /_/\___/_/\__,_/____/\__/   version 6.1.1
Type 'citation("mclust")' for citing this R package in publications.

fitting ...
  |======================================================================| 100%
Running mclust clustering:  14%|████████▏                                                | 1/7 [00:09<00:54,  9.09s/it]
fitting ...
  |======================================================================| 100%
Running mclust clustering:  29%|████████████████▎                                        | 2/7 [00:18<00:45,  9.10s/it]
fitting ...
  |======================================================================| 100%
Running mclust clustering:  43%|████████████████████████▍                                | 3/7 [00:30<00:41, 10.37s/it]
fitting ...
  |======================================================================| 100%
Running mclust clustering:  57%|████████████████████████████████▌                        | 4/7 [00:40<00:31, 10.56s/it]
fitting ...
  |======================================================================| 100%
Running mclust clustering:  71%|████████████████████████████████████████▋                | 5/7 [00:52<00:21, 10.79s/it]
fitting ...
  |======================================================================| 100%
Running mclust clustering:  86%|████████████████████████████████████████████████▊        | 6/7 [01:04<00:11, 11.29s/it]
fitting ...
  |======================================================================| 100%
Running mclust clustering: 100%|█████████████████████████████████████████████████████████| 7/7 [01:16<00:00, 10.93s/it]
>>> mclust clustering finished. Time elapsed: 76.50 seconds
>>> Computing consensus matrix...
>>> Consensus matrix computed. Time elapsed: 0.38 seconds
>>> Performing final Leiden clustering on consensus matrix...
>>> Consensus clustering completed.
>>> adata.obs['pre_domain'] generated!
>>> adata.obsm['consensus_freq'] generated!
>>> adata.obsm['clusters_results'] generated!
```

## 5.Topic Selection via Supervised Learning

```
SAGE.preprocess.topics_selection(adata, n_topics=40)
```

```python
>>> Start the genes_mri calculation ...
>>> Finish genes_mri calculation! Time taken: 8.98 seconds
>>> adata.var['genes_mri'] generated!
>>> Step1: Starting NMF calculation...
>>> NMF completed. 40 topics identified. Time taken: 41.71 seconds
>>> Step2: Filtering based on Topics Moran's I values...
>>> Stpe3: Filtering based on Random Forest importances...
>>> 14 topics selected !
>>> adata.obsm['W_nmf'], adata.varm['H_nmf'] generate!
>>> adata.uns['topic_mri_list'] generate!
>>> adata.uns['sorted_indices_imp'] generate!
>>> adata.uns['final_topics'] generate!
```

## 6. Draw Topics detected by RF

```python
SAGE.plot.plot_topics(adata, 
                    uns_key="final_topics", 
                    img_key=None, 
                    spot_size=180, 
                    ncols=9,
                    figsize=(4, 4),
                    fontsize=10,
                    frameon=False, 
                    legend_loc=False, 
                    colorbar_loc=None,
                    show=True)
```



## 7. Construction of high-specificity genes (HSGs)

```python
SAGE.preprocess.genes_selection(adata, n_genes=3000, lower_p=15, upper_p=99)
```

```python
percentile_genes
    Topic gene_lower  rank_lower gene_upper  rank_upper
0       0      WASF1         113      DCTN6        2927
1       1      RPL13          45   TMEM179B        2852
2       2     DNAJC6         123      SNTA1        2924
3       3  MTRNR2L12          17    C3orf18        2657
4       4      RPS3A         116      CHPF2        2921
5       5     COX6A1          33       NRAS        2731
6       6       NEFL          78      TRPC1        2898
7       7      ACOT7         152       VAT1        2928
8       8      RPLP2          74       PBLD        2897
9       9       EEF2          67       H1F0        2908
10     10      COX5B          47      MEF2A        2896
11     11     PODXL2         138       KLF3        2925
12     12   SLC9A3R1          65     CC2D1A        2893
13     13     TMSB4X          95     ZNF593        2908
number_svgs:627
number_no_svgs:1259
>>> HSGs selected!
>>> adata.uns['HSG'] generate!
>>> adata.varm['gene_topic_corr'] generate! (method='pearson')
>>> adata.uns['marker_genes_all_dict'] generate! (corr_threshold=0.2)
```

## Clustering

## 1. Consensus-driven Graph Construction

```python
SAGE.preprocess.optimize_graph_topology(
    adata,
    n_neig_coord=6,
    cut_side_thr=0.5,
    min_neighbor=2,
    n_neig_feat=9,
    verbose=True,
    use_rep="Region"
)
```

```python
>>> Graph_coord constructed!
>>> adata.obsm['adj_opt'] generate!
Removed edges (cut-side): 4379
Cut-side accuracy: 0.128
>>> Graph_feat constructed!
>>> adata.obsm['adj_feat'] generate!
Added edges (add-side): 7231
Add-side accuracy: 0.744
```

## 2. Draw SAG edge

```python
SAGE.plot.plot_neighbors_cut(adata,
                   img_key=None,
                   spot_size=180,
                   figsize=(5, 5),
                   frameon=False,
                   legend_loc=None,
                   colorbar_loc=None,
                   show=True)
```

## 3. Run SAGE

```python
# define model
model = SAGE.SAGE(adata, 
                  device=device, 
                  epochs=600)
adata  = model.train(epochs_t = 600)
```

```
Optimization finished for ST data
```

## 4. Domain clustering

```python
n_clusters = len(adata.obs["Region"].unique())
```

```python
SAGE.utils.clustering(adata, 
                     data= adata.obsm["emb_latent_att"], 
                     method='mclust', 
                     n_clusters=n_clusters, 
                     res = 0.3, 
                     radius=30,  
                     refinement=True)
```

```python
fitting ...
  |======================================================================| 100%
>>> Clustering completed using mclust with 7 clusters.
>>> adata.obsm['domain'] & ['mclust'] generate!
```

## 5. Save result

```python
adata.write_h5ad(output_result_dir+"/result.h5")
clusters = adata.obs["domain"] 
clusters.to_csv(output_result_dir+f"/clusters.csv",header = False)
embedding = adata.obsm["emb_latent_att"]
np.savetxt(output_result_dir+"/embedding.txt",embedding)

SAGE.utils.export_H_zscore_to_csv(adata, out_dir=output_process_dir)
SAGE.utils.export_Corr_to_csv(adata, out_dir=output_process_dir)
```

```
Zscore CSV file has been saved to E:/SAGE_workflow/Data_9/process_data\Zscore_genes_topics.csv
Corr CSV file has been saved to E:/SAGE_workflow/Data_9/process_data\Corr_genes_topics.csv
```

## 6. Plot clustering results

```python
# Read data
adata = sc.read(output_result_dir+'/result.h5')

# Plot clustering results
plt.rcParams["figure.figsize"] = (4,4)
sc.pl.spatial(adata, 
            img_key = None, 
            spot_size = 180,
            color = ["Region","domain"],
            title = ["Manual annotation",'clustering'],                
            na_in_legend = False,
            ncols = 2,
            size = 1)
```

## 7. Calculate ARI and NMI

```python
labels_true = adata.obs["Region"]
labels_pred = adata.obs["domain"]
X = adata.obsm["emb_latent_att"]
ARI = metrics.adjusted_rand_score(labels_true, labels_pred)
NMI = metrics.normalized_mutual_info_score(labels_true, labels_pred)
SC = metrics.silhouette_score(X, labels_pred)
print(f">>> ARI:{ARI:.3f}")
print(f">>> NMI:{NMI:.3f}")
print(f">>>  SC:{SC:.3f}")
```

```
>>> ARI:0.575
>>> NMI:0.713
>>>  SC:0.123
```

## 8. Plot UMAP and PAGA graph

```python
embedding = adata.obsm["emb_latent_att"]
np.savetxt(output_result_dir+"/embedding.txt",embedding)
```

```python
# adata = sc.read(output_result_dir+'/result.h5')
# adata.var_names_make_unique()

SAGE_embed = pd.read_csv(output_result_dir+"/embedding.txt",header = None, delim_whitespace=True)
labels_true = adata.obs["Region"].copy()
SAGE_embed.index = labels_true.index
adata.obsm["SAGE"] = SAGE_embed

# Plot
plt.rcParams["figure.figsize"] = (6,5)
sc.pp.neighbors(adata, use_rep="SAGE")
sc.tl.umap(adata)
sc.tl.paga(adata,groups='Region')
sc.pl.paga_compare(adata, color="Region",random_state=1,
                             size = 35,legend_fontsize=10,  node_size_scale=10,
                             frameon=False, show = False,fontoutline = 2)
```

