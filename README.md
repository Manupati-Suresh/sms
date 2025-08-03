# 📱 SMS Spam Classification Dashboard

A comprehensive machine learning web application for SMS spam detection built with Streamlit and scikit-learn.

## 🚀 Features

- **Interactive Web Dashboard** with 4 main sections:
  - 📊 Data Overview & Statistics
  - 🤖 Model Training & Evaluation
  - 🔍 Real-time Predictions
  - 📈 Data Analysis & Insights

- **Multiple ML Models**:
  - Naive Bayes
  - Logistic Regression
  - Random Forest
  - Support Vector Machine (SVM)

- **Advanced Text Processing**:
  - URL and phone number removal
  - Special character cleaning
  - Feature extraction (message length, word count, punctuation analysis)

- **Rich Visualizations**:
  - Interactive charts with Plotly
  - Word clouds for ham vs spam messages
  - Model performance comparisons
  - Feature distribution analysis

## 📋 Requirements

- Python 3.7+
- See `requirements.txt` for full dependency list

## 🛠️ Installation & Deployment

### Local Development

1. **Clone the repository**:
   ```bash
   git clone https://github.com/yourusername/sms-spam-classifier.git
   cd sms-spam-classifier
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application**:
   ```bash
   streamlit run app.py
   ```

4. **Open your browser** to `http://localhost:8501`

### Deploy to Streamlit Cloud

1. **Push your code to GitHub** (if not already done)
2. **Visit** [share.streamlit.io](https://share.streamlit.io)
3. **Connect your GitHub account** and select this repository
4. **Set the main file path** to `app.py`
5. **Deploy!** Streamlit Cloud will automatically handle dependencies

## 📊 Dataset

This project uses the SMS Spam Collection v.1 dataset containing 5,574 SMS messages labeled as ham (legitimate) or spam.

- **Ham messages**: 4,827 (86.6%)
- **Spam messages**: 747 (13.4%)

## 🎯 Usage

1. **Data Overview**: Explore dataset statistics and sample messages
2. **Model Training**: Configure and train multiple ML models
3. **Predictions**: Test the classifier with your own SMS messages
4. **Analysis**: Dive deep into data patterns and model insights

## 🔧 Model Performance

The application compares multiple algorithms and automatically identifies the best performing model based on accuracy metrics.

## 📁 Project Structure

```
sms-spam-classifier/
├── app.py                 # Main Streamlit application
├── requirements.txt       # Python dependencies
├── SMSSpamCollection     # Dataset file
├── README.md             # Project documentation
└── .gitignore           # Git ignore rules
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

## 🙏 Acknowledgments

- SMS Spam Collection dataset by Tiago A. Almeida and José María Gómez Hidalgo
- Built with Streamlit, scikit-learn, and Plotly