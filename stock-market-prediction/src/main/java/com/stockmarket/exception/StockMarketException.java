package com.stockmarket.exception;

import lombok.Getter;

@Getter
public class StockMarketException extends RuntimeException {
    private final String code;
    private final String message;
    private final String description;

    public StockMarketException(String code, String message, String description) {
        super(message);
        this.code = code;
        this.message = message;
        this.description = description;
    }

    public StockMarketException(String code, String message, String description, Throwable cause) {
        super(message, cause);
        this.code = code;
        this.message = message;
        this.description = description;
    }
}
