package com.stockmarket.service;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.kafka.annotation.KafkaListener;
import org.springframework.stereotype.Service;
import com.fasterxml.jackson.databind.ObjectMapper;

@Service
public class KafkaConsumerService {

    private static final Logger logger = LoggerFactory.getLogger(KafkaConsumerService.class);

    private final ObjectMapper objectMapper = new ObjectMapper();

    @KafkaListener(topics = "stock-prices", groupId = "stock-market-group")
    public void consumeMessage(String message) {
        try {
            logger.debug("Preparing to process message: {}", message);
            logger.info("Received message: {}", message);
            StockPriceUpdate stockPriceUpdate = objectMapper.readValue(message, StockPriceUpdate.class);
            // Add logic to process the stock price update
            logger.info("Successfully processed stock price update: {}", stockPriceUpdate);
        } catch (Exception e) {
            logger.warn("Error occurred while processing message: {}", e.getMessage());
            logger.error("Failed to process message: {}", message, e);
        }
    }

    // Define a nested class or replace with an actual model class
    public static class StockPriceUpdate {
        private String stockSymbol;
        private double price;

        // Getters and setters
        public String getStockSymbol() {
            return stockSymbol;
        }

        public void setStockSymbol(String stockSymbol) {
            this.stockSymbol = stockSymbol;
        }

        public double getPrice() {
            return price;
        }

        public void setPrice(double price) {
            this.price = price;
        }

        @Override
        public String toString() {
            return "StockPriceUpdate{" +
                    "stockSymbol='" + stockSymbol + '\'' +
                    ", price=" + price +
                    '}';
        }
    }
}