import unittest
from app import app

class TestApp(unittest.TestCase):

    def setUp(self):
        self.app = app.test_client()
        self.app.testing = True

    def test_predict_endpoint(self):
        response = self.app.get('/predict?symbol=AAPL')
        self.assertEqual(response.status_code, 200)
        self.assertIn('predictions', response.get_json())

if __name__ == '__main__':
    unittest.main()