package com.stockmarket.service;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.kafka.core.KafkaTemplate;
import org.springframework.stereotype.Service;

import com.fasterxml.jackson.databind.ObjectMapper;

@Service
public class KafkaProducerService {

    private static final String TOPIC = "stock-prices";
    private static final Logger logger = LoggerFactory.getLogger(KafkaProducerService.class);

    @Autowired
    private KafkaTemplate<String, String> kafkaTemplate;

    @Autowired
    private ObjectMapper objectMapper;

    public void sendMessage(Object message) {
        try {
            logger.debug("Preparing to publish message: {}", message);
            String jsonMessage = objectMapper.writeValueAsString(message);
            kafkaTemplate.send(TOPIC, jsonMessage);
            logger.info("Message successfully published to topic {}", TOPIC);
            logger.info("Message published to topic {}: {}", TOPIC, jsonMessage);
        } catch (Exception e) {
            logger.warn("Retrying message publication due to error: {}", e.getMessage());
            logger.error("Failed to publish message to topic {}: {}", TOPIC, e.getMessage(), e);
        }
    }
}