# 🔬 Skin Disease Prediction System

A web application that uses deep learning to predict skin diseases from images. Built with PyTorch and Streamlit.

## 🌟 Features

- **Image Upload**: Upload skin lesion images for analysis
- **AI Prediction**: Get predictions for 13 different skin disease categories
- **Confidence Scores**: View prediction confidence and probability distributions
- **Disease Information**: Detailed information about each disease type
- **Responsive Design**: Clean, modern web interface

## 🧠 Supported Diseases

The model can classify the following skin diseases:

1. **Actinic Keratosis** - Precancerous skin condition
2. **Basal Cell Carcinoma** - Most common skin cancer
3. **Dermatofibroma** - Benign skin growth
4. **Melanoma** - Most serious skin cancer
5. **Nevus Sebaceus** - Congenital skin lesion
6. **Pigmented Benign Keratosis** - Benign pigmented growth
7. **Seborrheic Keratosis** - Common benign growth in older adults
8. **Squamous Cell Carcinoma** - Common skin cancer
9. **Vascular Lesion** - Abnormal blood vessel growth
10. **Melanocytic Nevus** - Common mole
11. **Elastosis Perforans Serpiginosa** - Rare elastic tissue condition
12. **Lentigo Maligna** - Precancerous condition
13. **Blue Naevus** - Benign blue mole

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Installation

1. **Clone or download this repository**
   ```bash
   git clone <repository-url>
   cd skin-disease-prediction
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Prepare your trained model**
   - Save your trained PyTorch model as `best_model.pt` in the project directory
   - The model should be saved using `torch.save(model.state_dict(), 'best_model.pt')`

4. **Run the application**
   ```bash
   streamlit run app.py
   ```

5. **Open your browser**
   - Navigate to `http://localhost:8501`
   - Upload an image and get predictions!

## 📁 Project Structure

```
skin-disease-prediction/
├── app.py                 # Main Streamlit application
├── model.py              # CNN model definition and utilities
├── requirements.txt      # Python dependencies
├── README.md            # This file
└── best_model.pt        # Your trained model (add this)
```

## 🔧 Model Architecture

The CNN model consists of:

- **Input Layer**: 150x150 RGB images
- **Convolutional Layers**: 3 layers with 64, 128, and 256 filters
- **Pooling**: Max pooling after each conv layer
- **Fully Connected**: 5 layers with batch normalization and dropout
- **Output**: 13 classes for different skin diseases

## 📊 Usage

1. **Upload Image**: Use the file uploader to select a skin lesion image
2. **View Results**: See the predicted disease and confidence score
3. **Explore Details**: Check the disease information page for more details
4. **Analyze Probabilities**: View confidence scores for all disease categories

## ⚠️ Important Disclaimer

**This application is for educational and research purposes only.** It should not be used as a substitute for professional medical advice, diagnosis, or treatment. Always consult with a qualified healthcare provider for any medical concerns.

## 🛠️ Customization

### Adding New Diseases

To add support for new diseases:

1. Update the `SKIN_DISEASES` list in `model.py`
2. Add disease information to `DISEASE_INFO` in `app.py`
3. Retrain your model with the new classes
4. Update the model architecture if needed

### Modifying the Model

To use a different model architecture:

1. Update the `CNNArch` class in `model.py`
2. Ensure the output layer matches the number of classes
3. Update the preprocessing transforms if needed

## 🚀 Deployment

### Local Deployment
```bash
streamlit run app.py
```

### Cloud Deployment

For cloud deployment (Heroku, AWS, etc.):

1. Create a `Procfile`:
   ```
   web: streamlit run app.py --server.port=$PORT --server.address=0.0.0.0
   ```

2. Add a `runtime.txt`:
   ```
   python-3.9.0
   ```

3. Deploy using your preferred platform

## 📈 Performance Tips

- Use GPU if available for faster predictions
- Optimize image size before upload
- Consider model quantization for production deployment
- Implement caching for frequently accessed data

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 📞 Support

For questions or issues:
- Create an issue in the repository
- Contact the development team
- Check the documentation

## 🔗 Related Resources

- [PyTorch Documentation](https://pytorch.org/docs/)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [American Academy of Dermatology](https://www.aad.org/)
- [Skin Cancer Foundation](https://www.skincancer.org/)

---

**Remember**: This tool is for educational purposes only. Always consult healthcare professionals for medical advice.

