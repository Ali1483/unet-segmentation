# U-Net Segmentation
Binary segmentation of pedestrians (Penn-Fudan) and liver ultrasound images. Educational use only.

Run locally: `pip install -r requirements.txt`, then `streamlit run app.py`

Data: Penn-Fudan Pedestrian Database; Xu et al. (2022), Annotated Ultrasound Liver images, https://doi.org/10.5281/zenodo.7272660

Uploaded images are checked first: a pretrained YOLO11n must find a person, or the image must resemble the ultrasound samples. Pretrained YOLO11n models: Ultralytics (AGPL-3.0), https://github.com/ultralytics/ultralytics
