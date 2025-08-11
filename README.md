# Stock Market Prediction System

A full-stack application for predicting stock market trends using machine learning.

## 🚀 Features

- **Real-time Stock Data**: Fetches and processes real-time stock market data
- **Machine Learning Predictions**: Utilizes advanced ML models for stock price forecasting
- **User Authentication**: Secure JWT-based authentication system
- **Interactive Dashboard**: Modern UI for visualizing stock data and predictions
- **RESTful API**: Robust backend API built with Spring Boot
- **Event-Driven Architecture**: Uses Kafka for real-time data streaming

## 🛠 Tech Stack

### Backend
- Java 17
- Spring Boot 3.1.12
- Spring Security with JWT
- Spring Data JPA
- MySQL Database
- Apache Kafka
- Maven

### Frontend
- React.js
- Chart.js (for data visualization)
- Axios (for API calls)

### Machine Learning Service
- Python 3.x
- Flask
- Scikit-learn/PyTorch (for prediction models)

## 📦 Prerequisites

- Java 17 or higher
- Node.js (v14+)
- Python 3.8+
- MySQL 8.0+
- Apache Kafka
- Maven 3.6+

## 🚀 Getting Started

### Backend Setup

1. Clone the repository
2. Configure database in `application.properties`
3. Build the project:
   ```bash
   mvn clean install
   ```
4. Run the application:
   ```bash
   mvn spring-boot:run
   ```

### Frontend Setup

1. Navigate to the frontend directory:
   ```bash
   cd stock-market-frontend
   ```
2. Install dependencies:
   ```bash
   npm install
   ```
3. Start the development server:
   ```bash
   npm start
   ```

### ML Service Setup

1. Navigate to the ML service directory:
   ```bash
   cd flask-ml-service
   ```
2. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: .\venv\Scripts\activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Start the ML service:
   ```bash
   python app.py
   ```

## 🌐 API Documentation

API documentation is available at `http://localhost:8080/swagger-ui.html` when the backend is running.

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.
