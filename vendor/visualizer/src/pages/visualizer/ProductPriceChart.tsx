import Highcharts from 'highcharts';
import { ReactNode } from 'react';
import { ProsperitySymbol } from '../../models.ts';
import { useStore } from '../../store.ts';
import { getAskColor, getBidColor } from '../../utils/colors.ts';
import { Chart } from './Chart.tsx';

export interface ProductPriceChartProps {
  symbol: ProsperitySymbol;
}

export function ProductPriceChart({ symbol }: ProductPriceChartProps): ReactNode {
  const algorithm = useStore(state => state.algorithm)!;

  const series: Highcharts.SeriesOptionsType[] = [
    { type: 'line', name: 'Bid 3', color: getBidColor(0.5), marker: { symbol: 'square' }, data: [] },
    { type: 'line', name: 'Bid 2', color: getBidColor(0.75), marker: { symbol: 'circle' }, data: [] },
    { type: 'line', name: 'Bid 1', color: getBidColor(1.0), marker: { symbol: 'triangle' }, data: [] },
    { type: 'line', name: 'Mid price', color: 'gray', dashStyle: 'Dash', marker: { symbol: 'diamond' }, data: [] },
    { type: 'line', name: 'Ask 1', color: getAskColor(1.0), marker: { symbol: 'triangle-down' }, data: [] },
    { type: 'line', name: 'Ask 2', color: getAskColor(0.75), marker: { symbol: 'circle' }, data: [] },
    { type: 'line', name: 'Ask 3', color: getAskColor(0.5), marker: { symbol: 'square' }, data: [] },
    // Strategy overlay: submitted orders — bright, saturated, thick lines
    {
      type: 'line',
      name: 'My Bids',
      color: '#00d4ff',               // bright cyan — pops against green book bids
      lineWidth: 3,
      marker: { enabled: false },
      zIndex: 5,
      data: [],
    },
    {
      type: 'line',
      name: 'My Asks',
      color: '#ff00ff',               // bright magenta — pops against red book asks
      lineWidth: 3,
      marker: { enabled: false },
      zIndex: 5,
      data: [],
    },
    // My fills — bright, large, black-outlined markers (can't miss them)
    {
      type: 'scatter',
      name: 'My buys',
      color: '#00d4ff',
      marker: {
        symbol: 'triangle',
        radius: 7,
        lineWidth: 1.5,
        lineColor: '#000000',
      },
      zIndex: 6,
      data: [],
    },
    {
      type: 'scatter',
      name: 'My sells',
      color: '#ff00ff',
      marker: {
        symbol: 'triangle-down',
        radius: 7,
        lineWidth: 1.5,
        lineColor: '#000000',
      },
      zIndex: 6,
      data: [],
    },
    // Market trades split by aggression direction (inferred from trade price vs book at that ts).
    // Muted colors + small radii so they read as ambient flow, not primary features.
    {
      type: 'scatter',
      name: 'Mkt agg-buy (lifted ask)',  // buyer-initiated: price >= best_ask
      color: 'rgba(39, 174, 96, 0.6)',   // muted green, matches bid palette
      marker: { symbol: 'circle', radius: 3 },
      zIndex: 2,
      data: [],
    },
    {
      type: 'scatter',
      name: 'Mkt agg-sell (hit bid)',    // seller-initiated: price <= best_bid
      color: 'rgba(192, 57, 43, 0.6)',   // muted red, matches ask palette
      marker: { symbol: 'circle', radius: 3 },
      zIndex: 2,
      data: [],
    },
    {
      type: 'scatter',
      name: 'Mkt inside-spread',          // between best_bid and best_ask (rare)
      color: 'rgba(120, 120, 120, 0.5)',  // neutral gray
      marker: { symbol: 'circle', radius: 3 },
      zIndex: 2,
      data: [],
    },
  ];

  // Existing: populate bid/ask/mid bands from activity logs
  for (const row of algorithm.activityLogs) {
    if (row.product !== symbol) {
      continue;
    }

    for (let i = 0; i < row.bidPrices.length; i++) {
      (series[2 - i] as any).data.push([row.timestamp, row.bidPrices[i]]);
    }

    (series[3] as any).data.push([row.timestamp, row.midPrice]);

    for (let i = 0; i < row.askPrices.length; i++) {
      (series[i + 4] as any).data.push([row.timestamp, row.askPrices[i]]);
    }
  }

  // Strategy overlay: populate from algorithm.data (sandbox log rows)
  for (const row of algorithm.data) {
    const ts = row.state.timestamp;

    // Submitted orders: best (tightest) price per side
    const symbolOrders = row.orders[symbol];
    if (symbolOrders && symbolOrders.length > 0) {
      const buyOrders = symbolOrders.filter(o => o.quantity > 0);
      const sellOrders = symbolOrders.filter(o => o.quantity < 0);

      if (buyOrders.length > 0) {
        const bestBid = Math.max(...buyOrders.map(o => o.price));
        (series[7] as any).data.push([ts, bestBid]);
      }
      if (sellOrders.length > 0) {
        const bestAsk = Math.min(...sellOrders.map(o => o.price));
        (series[8] as any).data.push([ts, bestAsk]);
      }
    }

    // Fills: from ownTrades (lagged by one tick in the state, but trade
    // objects carry the original timestamp via trade.timestamp)
    const ownTrades = row.state.ownTrades[symbol];
    if (ownTrades && ownTrades.length > 0) {
      for (const trade of ownTrades) {
        if (trade.buyer === 'SUBMISSION') {
          (series[9] as any).data.push([trade.timestamp, trade.price]);
        } else if (trade.seller === 'SUBMISSION') {
          (series[10] as any).data.push([trade.timestamp, trade.price]);
        }
      }
    }

    // Market trades (bot-on-bot activity we did NOT fill). Split by
    // aggression direction inferred from trade price vs the current book:
    //   price >= best_ask → buyer-initiated (lifted the offer)  → series[11]
    //   price <= best_bid → seller-initiated (hit the bid)       → series[12]
    //   otherwise         → inside-spread trade (rare cross)     → series[13]
    const marketTrades = row.state.marketTrades[symbol];
    if (marketTrades && marketTrades.length > 0) {
      const depth = row.state.orderDepths[symbol];
      const buyKeys = depth ? Object.keys(depth.buyOrders).map(Number) : [];
      const sellKeys = depth ? Object.keys(depth.sellOrders).map(Number) : [];
      const bestBid = buyKeys.length > 0 ? Math.max(...buyKeys) : null;
      const bestAsk = sellKeys.length > 0 ? Math.min(...sellKeys) : null;

      for (const trade of marketTrades) {
        // Belt-and-suspenders: exclude any SUBMISSION trades
        if (trade.buyer === 'SUBMISSION' || trade.seller === 'SUBMISSION') {
          continue;
        }
        let targetIdx = 13; // inside-spread default
        if (bestAsk !== null && trade.price >= bestAsk) {
          targetIdx = 11; // aggressive buyer
        } else if (bestBid !== null && trade.price <= bestBid) {
          targetIdx = 12; // aggressive seller
        }
        (series[targetIdx] as any).data.push([trade.timestamp, trade.price]);
      }
    }
  }

  return <Chart title={`${symbol} - Price`} series={series} />;
}
