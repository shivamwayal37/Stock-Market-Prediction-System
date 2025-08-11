package com.stockmarket.service;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Service;
import org.springframework.web.client.RestTemplate;

@Service
public class PredictionService {

    private static final Logger logger = LoggerFactory.getLogger(PredictionService.class);

    @Value("${flask.ml.url}")
    private String flaskMlUrl;

    public String getPredictions(String symbol) {
        String url = flaskMlUrl + "/predict?symbol=" + symbol;
        logger.info("Fetching predictions from Flask ML service: {}", url);

        try {
            RestTemplate restTemplate = new RestTemplate();
            String response = restTemplate.getForObject(url, String.class);
            logger.info("Received predictions: {}", response);
            return response;
        } catch (Exception e) {
            logger.error("Error while fetching predictions: {}", e.getMessage(), e);
            throw new RuntimeException("Failed to fetch predictions");
        }
    }
}