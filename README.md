# Learning Intrinsic Hierarchy for Generalized Category Discovery

## Introduction

Generalized Category Discovery (GCD) aims to classify un-labeled data by leveraging knowledge from labeled cate-gories. While existing methods have achieved remarkableprogress, they often treat images as flat feature sets, neglecting the intrinsic hierarchy: where key objects dominate meaning and backgrounds serve as context. For instance, in im-ages of a dog either standing on grass or lying on a bed, thedog remains the central semantic element, whereas the back-ground varies. Motivated by this, we propose LEArning In-trinsic Hierarchy (LEAH), a lightweight module designed tomodel hierarchical structure within images. LEAH consistsof two components: a pruner that filters task irrelevant to-kens to extract key objects, and a constructor that embeds keyobjects and full images into hyperbolic space using adaptiveentailment cones to capture compositional semantics. LEAHcan be easily integrated into existing GCD frameworks withminimal modification. When applied to SimGCD, it achievesup to 13.2% accuracy improvement on fine-grained bench-marks, demonstrating its effectiveness in discovering subtleinter-class differences through hierarchical modeling.

### Config

Set paths to datasets and desired log directories in ```config.py```


### Datasets

We use fine-grained benchmarks in this paper, including:

* [CUB-200-2011](http://www.vision.caltech.edu/visipedia-data/CUB-200-2011/CUB_200_2011.tgz)
* Stanford Cars ([Img](http://imagenet.stanford.edu/internal/car196/car_ims.tgz), [Annotation](http://imagenet.stanford.edu/internal/car196/cars_annos.mat))
- [FGVC-Aircraft](https://www.robots.ox.ac.uk/~vgg/data/fgvc-aircraft/)


We use oarse-grained benchmarks in this paper, including:

* [CIFAR-10/100](https://pytorch.org/vision/stable/datasets.html)
* [ImageNet](https://image-net.org/download.php)

### Scripts

**Train the model**:

```
bash scripts/run_${DATASET_NAME}.sh
```

## Experimental Results
Our results on  whole five datasets:
![workflow](assets/results.png)


## Acknowledgements

The code repo is largely built on this [repo](https://github.com/sgvaze/generalized-category-discovery).

# Citations
If you use our code, please cite our work. :)
```bib
@inproceedings{duan2026learning,
  title={Learning Intrinsic Hierarchy for Generalized Category Discovery},
  author={Duan, Yu and He, Junzhi and Hu, Zhanxuan and Ji, Mengda and Wang, Rong and Gao, Quanxue},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  volume={40},
  number={25},
  pages={20950--20958},
  year={2026}
}
```