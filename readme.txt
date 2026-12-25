
This project is developed and tested in the following environments.
Python 3.8
PyTorch 2.0.1 
torchattacks 3.4.0
CUDA 11.7
Ubuntu 16.04



This is the example command for training:
python PILO.py
--adv_train
--data_root
./data_root
--model_root
./model_root
--dataset
dataname
--num_classes
--model_arch
 ['resnet18', 'resnet50'] 
--model-path
./resnet18_linf_eps4.0.ckpt
--r_adv
r_adv
--learning_rate
lr


This is the example command for test:
python test.py
--adv_train
--data_root
./data_root
--model_root
./model_root
--dataset
dataname
--num_classes
--model_arch
 ['resnet18', 'resnet50'] 
--model-path
./resnet18_linf_eps4.0.ckpt
--load_checkpoint
./checkpoint_best.pth
--todo
test
--r_adv
r_adv