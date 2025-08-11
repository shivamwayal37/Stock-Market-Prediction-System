package com.stockmarket.exception;

public class StockNotFoundException extends StockMarketException {
    public StockNotFoundException(String symbol) {
        super("STOCK_NOT_FOUND", 
            "Stock not found", 
            "Stock with symbol " + symbol + " does not exist in the database");
    }
}
