## Selected Topics

| Idea | Paradigm | Lab | Interest | Feasibility | Status |
| ---  |    ---   | --- |    ---   |     ---     |   ---  |
| Local Government Citizen Services Assistant (Permits and Requirements)|Public Service/RAG (NLP) | -- | 4/5 | 5/5 | Proposed |
| Credit Card Fraud Detection Under Extreme Class Imbalance |Finance / Classical ML | -- | 2/5 | 2/5 | Proposed |
| Traffic Sign Recognition With Transfer Learning |Transportation / Computer Vision | -- | 3/5 | 3/5 | Proposed |
| Detecting Deepfake Images Through Transfer Learning and Frequency-Domain Features | Deep Learning/Transfer Learning | -- | 3/5 | 3/5 | Proposed |
| Identifying Invasive Plant Species Through Transfer Learning | Computer Vision / CNN | -- | 3/5 | 3/5 | Proposed |
| Detecting Fake Online Marketplace Sellers Through Transaction and Account Behavior   | Classification / Anomaly Detection |  | 4/5 | 4/5 | Proposed |

---

### 1. Local Government Citizen Services Assistant (Permits and Requirements)

- **Idea:**  A RAG app that answers questions about permits and certificates from published citizen's charters and cites the source page.
- **Problem it addresses:** Citizens often struggle to find accurate information about government requirements, application procedures, and necessary documents.
- **Closest existing work:** Government FAQ chatbots and document-based question-answering systems.
- **Data needed:** Published citizen's charters, permit requirements, government forms, and application guidelines.
- **Compute needed:** Python, Google Colab, LLM API, and a vector database.
- **Biggest risk:** Outdated or incomplete documents may cause the system to provide incorrect answers.
- **Team interest:** 4/5. **Feasibility:** 5/5

### 2. Credit Card Fraud Detection Under Extreme Class Imbalance

- **Idea:** A leakage-free scikit-learn pipeline with class weighting that compares classifiers on precision, recall and F1.
- **Problem it addresses:** Credit card fraud is difficult to detect because fraudulent transactions make up only a small portion of all transactions.
- **Closest existing work:** Fraud detection using Logistic Regression, Random Forest, and other machine learning classifiers.
- **Data needed:** Public credit card transaction datasets containing legitimate and fraudulent transactions.
- **Compute needed:** Python, Google Colab, Pandas, and Scikit-learn.
- **Biggest risk:** Severe class imbalance may cause models to overlook fraudulent transactions.
- **Team interest:**  2/5· **Feasibility:** 2/5

### 3. Traffic Sign Recognition With Transfer Learning

- **Idea:** A fine-tuned pretrained CNN compared with a baseline trained from scratch on the same split.
- **Problem it addresses:** Incorrect traffic sign recognition can affect road safety and the reliability of intelligent transportation systems.
- **Closest existing work:** Traffic sign classification using CNN architectures such as ResNet, MobileNet, and EfficientNet.
- **Data needed:**Public traffic sign image datasets such as German Traffic Sign Recognition Benchmark (GTSRB).
- **Compute needed:** Python, Google Colab GPU, TensorFlow or PyTorch, and OpenCV.
- **Biggest risk:** Poor lighting, blurry images, and unusual viewing angles may reduce recognition accuracy.
- **Team interest:** 3/5 · **Feasibility:** 3/5

### 4.Detecting Deepfake Images Through Transfer Learning and Frequency-Domain Features

- **Idea:** Create a deepfake detection system that combines pretrained CNN models and frequency-domain analysis to identify manipulated or AI-generated facial images.
- **Problem it addresses:** Deepfake images make it difficult to distinguish authentic photos from manipulated ones, increasing the risk of misinformation and identity fraud.
- **Closest existing work:** CNN-based deepfake detection using EfficientNet, ResNet, and FFT-based image analysis.
- **Data needed:** FaceForensics++ and Celeb-DF datasets containing real and manipulated facial images.
- **Compute needed:** Google Colab GPU, Python, TensorFlow, OpenCV, and NumPy.
- **Biggest risk:** The model may struggle to detect unfamiliar deepfake techniques or heavily compressed images.
- **Team interest:** 3/5 · **Feasibility:** 3/5

### 5.Identifying Invasive Plant Species Through Transfer Learning

- **Idea:** Develop an image classification system that identifies invasive plant species using pretrained CNN models and visual characteristics such as leaf shape, texture, and color.
- **Problem it addresses:** Invasive plants can threaten native biodiversity and agricultural environments when they are not identified and managed early.
- **Closest existing work:** Plant species recognition using EfficientNet, MobileNet, and ResNet.
- **Data needed:** Public plant image datasets and locally collected images of selected invasive plant species.
- **Compute needed:** Python, Google Colab GPU, TensorFlow or PyTorch, and OpenCV.
- **Biggest risk:** Similar-looking plant species and limited local image samples may reduce classification accuracy.
- **Team interest:** 3/5 · **Feasibility:** 3/5

### 6. Detecting Fake Online Marketplace Sellers Through Transaction and Account Behavior

- **Idea:** Develop a machine learning model that identifies potentially fraudulent marketplace sellers using account activity, transaction history, and customer interaction patterns.
- **Problem it addresses:** Fraudulent online sellers can deceive buyers through fake listings, suspicious transactions, and misleading account information.
- **Closest existing work:** E-commerce fraud detection using Random Forest, Gradient Boosting, and anomaly detection.
- **Data needed:**Public e-commerce transaction datasets, seller activity records, and labeled fraudulent account data.
- **Compute needed:** Python, Google Colab, Pandas, and Scikit-learn.
- **Biggest risk:** Public datasets may lack detailed seller-level behavioral information.
- **Team interest:** 4/5 · **Feasibility:** 4/5