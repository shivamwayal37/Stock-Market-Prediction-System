package com.stockmarket.repository;

import com.stockmarket.entity.StockPrice;
import org.springframework.data.jpa.repository.JpaRepository;
import org.springframework.stereotype.Repository;

import java.time.LocalDateTime;
import java.util.List;

@Repository
public interface StockPriceRepository extends JpaRepository<StockPrice, Long> {
    List<StockPrice> findByStockIdAndDateBetween(Long stockId, LocalDateTime startDate, LocalDateTime endDate);
    List<StockPrice> findByStockIdOrderByDateDesc(Long stockId);
    StockPrice findByStockIdAndDate(Long stockId, LocalDateTime date);
}
