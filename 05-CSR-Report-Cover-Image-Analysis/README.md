# Visual Framing of Sustainability in CSR Report Covers

**Tools:** Python, Pandas, NumPy, Pillow, scikit-image, Scikit-learn, PyMuPDF, PyTorch, Hugging Face CLIP  
**Project type:** Academic research project – Group 19  
**Course:** Data Analysis and Visualization  
**Study period:** 2008–2017

## Overview

A group research project examining how financial services organisations communicate sustainability through the visual design of their Corporate Social Responsibility (CSR) report covers.

The study analysed 597 CSR report covers from 317 organisations across 66 countries, exploring visual patterns, changes over time and differences across languages and geographical regions.

## Data Preparation and Methodology

- Extracted and filtered financial services report records from an RDS dataset.
- Processed PDF reports and extracted their first pages as JPEG images.
- Matched report records with available images and prepared a master dataset.
- Organised and renamed image files to support manual validation.
- Used Python-based image analysis to extract visual features, including dominant colours, text density, whitespace, visual complexity and colourfulness.
- Experimented with automated image classification using CLIP and applied manual classification for the final visual-element analysis.
- Applied feature scaling and K-Means clustering to identify three distinct cover design strategies.
- Compared visual patterns across publication years, report languages and geographical regions.

## Key Findings

- White was the dominant primary colour, appearing on 66% of covers, followed by blue (13.6%) and grey (7.5%).
- Green was the primary colour in only 2.8% of covers.
- Company logos appeared on 84.9% of covers.
- Cluster analysis identified three design strategies:
  - Minimalist Corporate Covers (41.4%)
  - Nature Image Covers (31.0%)
  - Complex Graphic Covers (27.6%)
- Nature imagery increased from 33.1% in 2008–2012 to 39.9% in 2015–2017.
- English-language reports showed higher text density and visual complexity, while non-English reports generally used more whitespace.
- Visual strategies also differed across geographical regions.

## Skills Demonstrated

- Python-based data processing
- Data cleaning and preparation
- PDF and image processing
- Computational image analysis
- Feature extraction
- Image classification experimentation
- K-Means clustering
- Data visualisation
- Exploratory and comparative analysis
- Research and interpretation

## Project Materials

The final research report, Python scripts and supporting visualisations will be added here.
