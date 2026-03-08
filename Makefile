PYTHON ?= python3

.PHONY: train generate gif test

train:
	$(PYTHON) scripts/train.py --data-root dani_pics --output-dir outputs/face_dcgan --epochs 300 --batch-size 16

generate:
	$(PYTHON) scripts/generate.py --weights outputs/face_dcgan/generator_final.pth --output outputs/face_dcgan/generated_grid.png --num-images 16

gif:
	$(PYTHON) scripts/make_gif.py --samples-dir outputs/face_dcgan/samples --output outputs/face_dcgan/training_evolution.gif --fps 2

test:
	$(PYTHON) -m pytest -q
