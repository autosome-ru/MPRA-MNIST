# Fromel dataset

## Main Information TODO

(see [Usage Example](https://github.com/autosome-ru/MPRA-MNIST/tree/main/mpramnist/Fromel2025)).


## Tasks TODO


### Data Representation TODO

```
Element     Cell_Type       Chromosome      Position        Ref     Alt     Value
BCL11A	    HEL92.1.7	        2	           60494939	    C	    -	    -0.34
BCL11A	    HEL92.1.7	        2	           60494939	    C	    A	    -0.05
BCL11A	    HEL92.1.7	        2	           60494939	    C	    G	    -0.13
...
PKLR-24h	K562	            1	           155301804	A	    G   	-0.09
PKLR-24h	K562	            1	           155301804	A	    T   	-0.04
...
TERT-HEK	HEK293T	            5	           1295069	    G	    C   	-0.26	
TERT-HEK	HEK293T	            5	           1295069	    G	    T   	-0.4
...
```

## Parameters TODO

### **split : str, optional**

Specifies how to split the data. Currently only "test" is supported.
Default is "test".

### **transform : callable, optional**

Transformation applied to each sequence object.

### **target_transform : callable, optional**

Transformation applied to the target data (**expression values).

### **root : str, optional**

Root directory where data is stored. If None, uses default data directory.

## Data Handling Considerations TODO


8) **Example Usage**:   See [Usage Example](https://github.com/autosome-ru/MPRA-MNIST/tree/main/mpramnist/Fromel2025) for detailed usage example and training

## Examples TODO


See [Usage Example](https://github.com/autosome-ru/MPRA-MNIST/tree/main/mpramnist/Fromel2025) for detailed usage example and training

## Launch Parameters

```bash
#MPRALegNet
python3 Fromel_model_launch.py --model MPRALegNet --lr 0.005 --wd 2e-1 --result_dir ./fromel_legnet.tsv --batch_size 1024 --epoch_num 50 --runs 5 --cell_types HSPC
python3 Fromel_model_launch.py --model MPRALegNet --lr 0.005 --wd 2e-1 --result_dir ./fromel_legnet.tsv --batch_size 1024 --epoch_num 50 --runs 5 --cell_types K562
#Malinois
python3 Fromel_model_launch.py --model Malinois --lr 0.005 --wd 2e-1 --result_dir ./fromel_malinois.tsv --batch_size 1024 --epoch_num 50 --runs 5 --cell_types HSPC
python3 Fromel_model_launch.py --model Malinois --lr 0.005 --wd 2e-1 --result_dir ./fromel_malinois.tsv --batch_size 1024 --epoch_num 50 --runs 5 --cell_types K562
#MPRAnn
python3 Fromel_model_launch.py --model MPRAnn --lr 0.005 --wd 2e-1 --result_dir ./fromel_mprann.tsv --batch_size 1024 --epoch_num 50 --runs 5 --cell_types HSPC
python3 Fromel_model_launch.py --model MPRAnn --lr 0.005 --wd 2e-1 --result_dir ./fromel_mprann.tsv --batch_size 1024 --epoch_num 50 --runs 5 --cell_types K562
#PARM
python3 Fromel_model_launch.py --model PARM --lr 0.005 --wd 2e-1 --result_dir ./fromel_parm.tsv --batch_size 1024 --epoch_num 50 --runs 5 --cell_types HSPC
python3 Fromel_model_launch.py --model PARM --lr 0.005 --wd 2e-1 --result_dir ./fromel_parm.tsv --batch_size 1024 --epoch_num 50 --runs 5 --cell_types K562
#DREAM-RNN
python3 Fromel_model_launch.py --model DREAM-RNN --lr 0.0005 --wd 2e-2 --result_dir ./fromel_dream-rnn.tsv --batch_size 1024 --epoch_num 50 --runs 5 --cell_types HSPC
python3 Fromel_model_launch.py --model DREAM-RNN --lr 0.005 --wd 2e-1 --result_dir ./fromel_dream-rnn.tsv --batch_size 1024 --epoch_num 50 --runs 5 --cell_types K562
```

```bash
# ModernGENA-base
python Fromel_hf_model_launch.py --model moderngena-base --cell_type <HSPC|K562> --runs 5
# ModernGENA-large
python Fromel_hf_model_launch.py --model moderngena-large --cell_type HSPC --runs 5 --batch_size 128 --scheduler step_cosine --warmup_ratio 0.06
python Fromel_hf_model_launch.py --model moderngena-large --cell_type K562 --runs 5
# NTv3
python Fromel_hf_model_launch.py --model ntv3 --cell_type <HSPC|K562> --runs 5
# Caduceus-PS
python Fromel_hf_model_launch.py --model caduceus --cell_type <HSPC|K562> --runs 5
# DNABERT-2
python Fromel_hf_model_launch.py --model dnabert2 --cell_type <HSPC|K562> --runs 5 --epoch_num 20 --lr 3e-5 --scheduler step_cosine --warmup_ratio 0.1 --ema_decay 0.99
```

## Achieved Performance Using Basic Models

Pearson correlation, r 

| Cell type | Promoter Type | Original performance | MPRALegnet | Mprann | Malinois | PARM | DREAM-RNN |
|-----------|:---------------:|:---------------:|:----------------:|:-------------------:|:--------------------:|:--------------------:|:--------------------:|
| HSPC | Synthetic | 0,5985210255 | 0,6217104685 | 0,6401711542 | 0,4739 | 0,5116 | -0,0058 |
| HSPC | Complex synthetic | 0,5127548973 | 0,5290360861 | 0,5479937443 | 0,5662 | 0,6268 | 0,0019 |
| HSPC | Genome | -0,02053 | 0,1031066064 | 0,005271940564 | 0,0495 | 0,0677 | 0,0169 |
| HSPC | Generated | 0,6440018327 | 0,68409 | 0,6647506665 | 0,6407 | 0,6988 | -0,018 |
| K562 | Synthetic | #N/A | 0,8542356168 | 0,8366548958 | 0,8045 | 0,8452 | 0,8037 |

| Cell type | Test set | Original performance | ModernGENA-base | ModernGENA-large | NTv3 | Caduceus-PS | DNABERT-2 |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| HSPC | Synthetic | 0.5985 | 0.5674 | 0.6061 | 0.5921 | 0.5458 | 0.5762 |
| HSPC | Complex synthetic | 0.5128 | 0.5003 | 0.5100 | 0.5087 | 0.4810 | 0.5026 |
| HSPC | Genome | -0.0205 | -0.0015 | 0.0888 | 0.0684 | 0.0732 | 0.0615 |
| HSPC | Generated | 0.6440 | 0.5990 | 0.6469 | 0.6145 | 0.5759 | 0.5998 |
| K562 | Synthetic | #N/A | 0.8069 | 0.8286 | 0.8341 | 0.8059 | 0.8027 |

## Citation TODO

When using this dataset, please cite the original publication:
