PYTHON ?= python3

.PHONY: prepare train generate gif plot latent-walk ablation summary demo test

prepare:
	$(PYTHON) scripts/prepare_faces.py --input-root dani_pics --output-root data/processed_faces --augment-copies 1

train:
	$(PYTHON) scripts/train.py --data-root data/processed_faces --output-dir outputs/face_dcgan --epochs 300 --batch-size 16

generate:
	$(PYTHON) scripts/generate.py --weights outputs/face_dcgan/generator_final.pth --output outputs/face_dcgan/generated_grid.png --num-images 16

gif:
	$(PYTHON) scripts/make_gif.py --samples-dir outputs/face_dcgan/samples --output outputs/face_dcgan/training_evolution.gif --fps 2

plot:
	$(PYTHON) scripts/plot_history.py --history outputs/face_dcgan/history.csv --output outputs/face_dcgan/history_plot.png

latent-walk:
	$(PYTHON) scripts/latent_walk.py --weights outputs/face_dcgan/generator_final.pth --output outputs/face_dcgan/latent_walk.gif --steps 40

ablation:
	$(PYTHON) scripts/run_ablation.py --data-root data/processed_faces --base-output outputs/ablations --epochs 120

summary:
	$(PYTHON) scripts/summarize_runs.py --outputs-root outputs --output-csv outputs/run_summary.csv --output-md outputs/run_summary.md --top-k 10

demo:
	streamlit run webapp/streamlit_app.py

test:
	$(PYTHON) -m pytest -q
