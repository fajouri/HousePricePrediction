# House Price Prediction API

This project provides a simple API to predict house prices based on square footage.

## Setup

1.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

2.  **Run the application:**
    ```bash
    uvicorn app:app --reload
    ```

## API Endpoints

*   `GET /`: Welcome message.
*   `POST /predict`: Predicts the house price based on square footage.
    *   **Request body:**
        ```json
        {
          "Square_Footage": 1500
        }
        ```
    *   **Response:**
        ```json
        {
          "predicted_price": 250000.00,
          "input": {
            "Square_Footage": 1500
          }
        }
        ```
*   `GET /docs`: API documentation.

## Running Tests

To run the tests, use the following command:

```bash
pytest
```