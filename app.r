# ============================================================
# VSDIS — Vehicle Sensor Data Intelligence System
# Shiny Dashboard  |  app.r
#
# HOW TO RUN:
#   1. Run VSDIS_CODE.r first — this creates train_data, test_data,
#      xgb_model, rf_model, and feature_cols in your environment.
#   2. Then run: shiny::runApp("app.r")
# ============================================================

library(shiny)
library(DT)
library(ggplot2)
library(xgboost)
library(randomForest)
library(dplyr)

# ── Prepare dashboard data ───────────────────────────────────
# BUG FIX: original used `data <- test_data` which shadows base R's
# data() function. Renamed to dashboard_data throughout.

# XGBoost class predictions
xgb_matrix      <- model.matrix(~ . - 1, data = as.data.frame(test_data[, feature_cols]))
xgb_pred_raw    <- predict(xgb_model, xgb_matrix)
xgb_pred_labels <- factor(xgb_pred_raw, labels = levels(train_data$Engine_Condition))

# XGBoost probability scores (softprob) for confidence display
xgb_model_prob <- xgboost(
  data = xgb.DMatrix(
    data  = model.matrix(~ . - 1, data = as.data.frame(train_data[, feature_cols])),
    label = as.numeric(train_data$Engine_Condition) - 1
  ),
  objective   = "multi:softprob",
  num_class   = 3,
  nrounds     = 100,
  max_depth   = 6,
  eta         = 0.1,
  eval_metric = "mlogloss",
  verbose     = 0
)

prob_matrix <- matrix(
  predict(xgb_model_prob, xgb_matrix),
  ncol  = 3,
  byrow = TRUE
)
colnames(prob_matrix) <- levels(train_data$Engine_Condition)

# RF predictions
rf_pred_labels <- predict(rf_model, as.data.frame(test_data[, feature_cols]))

dashboard_data <- test_data %>%
  mutate(
    XGBoost_Prediction = xgb_pred_labels,
    RF_Prediction      = rf_pred_labels,
    Confidence_Pct     = round(apply(prob_matrix, 1, max) * 100, 1)
  )

condition_colors <- c("Normal" = "#2ecc71", "Warning" = "#f39c12", "Fail" = "#e74c3c")

# ── UI ───────────────────────────────────────────────────────
ui <- fluidPage(

  tags$head(tags$style(HTML("
    body { font-family: 'Helvetica Neue', sans-serif; background: #f8f9fa; }
    .alert-fail    { background:#fde8e8; color:#c0392b; border-left:4px solid #e74c3c;
                     padding:10px 14px; border-radius:6px; font-weight:bold; margin-top:8px; }
    .alert-warning { background:#fef9e7; color:#9a6700; border-left:4px solid #f1c40f;
                     padding:10px 14px; border-radius:6px; font-weight:bold; margin-top:8px; }
    .alert-normal  { background:#eafaf1; color:#1e8449; border-left:4px solid #2ecc71;
                     padding:10px 14px; border-radius:6px; margin-top:8px; }
    .metric-box    { background:#fff; border:1px solid #dee2e6; border-radius:8px;
                     padding:12px 16px; text-align:center; margin-bottom:8px; }
    .metric-val    { font-size:22px; font-weight:600; }
    .metric-lbl    { font-size:12px; color:#6c757d; }
  "))),

  titlePanel("\U0001F697 VSDIS — Vehicle Sensor Data Intelligence System"),

  sidebarLayout(
    sidebarPanel(
      width = 3,

      selectInput("vehicle", "Select Vehicle ID",
                  choices = unique(dashboard_data$Vehicle_ID)),

      sliderInput("filter_rpm", "Min Engine RPM",
                  min   = floor(min(dashboard_data$Engine_RPM)),
                  max   = ceiling(max(dashboard_data$Engine_RPM)),
                  value = floor(min(dashboard_data$Engine_RPM)),
                  step  = 50),

      hr(),
      uiOutput("metric_boxes"),
      hr(),
      uiOutput("maintenance_alert"),
      hr(),
      textOutput("danger_vehicle"),
      br(),
      downloadButton("download_data", "Download Filtered Data")
    ),

    mainPanel(
      width = 9,
      tabsetPanel(
        tabPanel("Sensor Table",        br(), DTOutput("table")),
        tabPanel("Engine RPM Trend",    br(), plotOutput("rpm_plot",     height = "380px")),
        tabPanel("Prediction Summary",  br(), plotOutput("pred_dist",    height = "340px")),
        tabPanel("Sensor Correlation",  br(), plotOutput("scatter_plot", height = "340px")),
        tabPanel("Model Comparison",    br(), plotOutput("model_compare", height = "340px")),
        tabPanel("Row Details",         br(), verbatimTextOutput("selected_row"))
      )
    )
  )
)

# ── Server ───────────────────────────────────────────────────
server <- function(input, output, session) {

  filtered_data <- reactive({
    dashboard_data %>%
      filter(Vehicle_ID == input$vehicle,
             Engine_RPM >= input$filter_rpm)
  })

  # ── Metric boxes ───────────────────────────────────────────
  output$metric_boxes <- renderUI({
    d <- filtered_data()
    tagList(
      fluidRow(
        column(6, div(class = "metric-box",
          div(class = "metric-val", nrow(d)),
          div(class = "metric-lbl", "Records")
        )),
        column(6, div(class = "metric-box",
          div(class = "metric-val", style = "color:#c0392b;",
              sum(d$XGBoost_Prediction == "Fail")),
          div(class = "metric-lbl", "Fail predictions")
        ))
      ),
      fluidRow(
        column(6, div(class = "metric-box",
          div(class = "metric-val", style = "color:#9a6700;",
              sum(d$XGBoost_Prediction == "Warning")),
          div(class = "metric-lbl", "Warnings")
        )),
        column(6, div(class = "metric-box",
          div(class = "metric-val", round(mean(d$Engine_RPM), 0)),
          div(class = "metric-lbl", "Avg RPM")
        ))
      )
    )
  })

  # ── Maintenance alert ───────────────────────────────────────
  output$maintenance_alert <- renderUI({
    latest <- tail(filtered_data(), 1)
    if (nrow(latest) == 0) return(NULL)
    pred <- as.character(latest$XGBoost_Prediction)
    conf <- latest$Confidence_Pct

    cls  <- switch(pred,
      Fail    = "alert-fail",
      Warning = "alert-warning",
      Normal  = "alert-normal"
    )
    icon <- switch(pred,
      Fail    = "\u26A0 Immediate maintenance required!",
      Warning = "\u26A0 Monitor closely — Warning state",
      Normal  = "\u2705 System operating normally"
    )
    div(class = cls,
      icon, br(),
      tags$small(paste0("Confidence: ", conf, "%"))
    )
  })

  # ── Most at-risk vehicle ────────────────────────────────────
  output$danger_vehicle <- renderText({
    fc <- table(dashboard_data$Vehicle_ID[dashboard_data$XGBoost_Prediction == "Fail"])
    if (length(fc) == 0) return("No vehicles need urgent attention.")
    paste("\U0001F6A8 Most at risk:", names(which.max(fc)),
          "\u2014", max(fc), "Fail predictions")
  })

  # ── Sensor table ────────────────────────────────────────────
  output$table <- renderDT({
    cols <- c("Timestamp", "Engine_RPM", "Coolant_Temp", "Oil_Temp",
              "Battery_Voltage", "Engine_Condition",
              "XGBoost_Prediction", "RF_Prediction", "Confidence_Pct")
    datatable(
      filtered_data()[, cols],
      selection = "single",
      rownames  = FALSE,
      options   = list(pageLength = 10, scrollX = TRUE)
    ) %>%
      formatStyle(
        "XGBoost_Prediction",
        target          = "row",
        backgroundColor = styleEqual(
          c("Normal", "Warning", "Fail"),
          c("#eafaf1", "#fef9e7", "#fde8e8")
        )
      ) %>%
      formatStyle(
        "Confidence_Pct",
        background         = styleColorBar(c(0, 100), "#aed6f1"),
        backgroundSize     = "100% 80%",
        backgroundRepeat   = "no-repeat",
        backgroundPosition = "center"
      )
  })

  # ── RPM trend plot ──────────────────────────────────────────
  output$rpm_plot <- renderPlot({
    d <- filtered_data()
    if (nrow(d) == 0) return(NULL)
    ggplot(d, aes(x = Timestamp, y = Engine_RPM)) +
      geom_line(color = "steelblue", linewidth = 0.8) +
      geom_point(aes(color = XGBoost_Prediction), size = 2.5) +
      scale_color_manual(values = condition_colors) +
      labs(title  = paste("Engine RPM Over Time \u2014", input$vehicle),
           x = "Timestamp", y = "Engine RPM", color = "Prediction") +
      theme_minimal(base_size = 13)
  })

  # ── Prediction distribution ─────────────────────────────────
  output$pred_dist <- renderPlot({
    d <- dashboard_data %>% filter(Vehicle_ID == input$vehicle)
    if (nrow(d) == 0) return(NULL)
    d %>%
      count(XGBoost_Prediction) %>%
      mutate(pct = round(n / sum(n) * 100, 1)) %>%
      ggplot(aes(x = XGBoost_Prediction, y = n, fill = XGBoost_Prediction)) +
      geom_col(width = 0.55) +
      geom_text(aes(label = paste0(n, " (", pct, "%)")), vjust = -0.4, size = 4) +
      scale_fill_manual(values = condition_colors) +
      labs(title = paste("Prediction Distribution \u2014", input$vehicle),
           x = "Condition", y = "Count") +
      theme_minimal(base_size = 13) +
      theme(legend.position = "none")
  })

  # ── Sensor scatter ──────────────────────────────────────────
  output$scatter_plot <- renderPlot({
    d <- filtered_data()
    if (nrow(d) == 0) return(NULL)
    ggplot(d, aes(x = Coolant_Temp, y = Oil_Temp, color = XGBoost_Prediction)) +
      geom_point(size = 2.5, alpha = 0.8) +
      scale_color_manual(values = condition_colors) +
      labs(title  = paste("Coolant vs Oil Temperature \u2014", input$vehicle),
           x = "Coolant Temp (\u00B0C)", y = "Oil Temp (\u00B0C)", color = "Prediction") +
      theme_minimal(base_size = 13)
  })

  # ── RF vs XGBoost agreement ─────────────────────────────────
  output$model_compare <- renderPlot({
    d <- filtered_data()
    if (nrow(d) == 0) return(NULL)
    d %>%
      mutate(Agreement = if_else(as.character(XGBoost_Prediction) ==
                                   as.character(RF_Prediction), "Agree", "Disagree")) %>%
      count(XGBoost_Prediction, Agreement) %>%
      ggplot(aes(x = XGBoost_Prediction, y = n, fill = Agreement)) +
      geom_col(position = "stack", width = 0.55) +
      scale_fill_manual(values = c("Agree" = "#2ecc71", "Disagree" = "#e74c3c")) +
      labs(title = paste("RF vs XGBoost Agreement \u2014", input$vehicle),
           x = "XGBoost Prediction", y = "Count", fill = "Models") +
      theme_minimal(base_size = 13)
  })

  # ── Row details ─────────────────────────────────────────────
  output$selected_row <- renderPrint({
    sel <- input$table_rows_selected
    if (length(sel)) {
      print(as.data.frame(filtered_data()[sel, ]))
    } else {
      cat("Click a row in the Sensor Table to view full details.")
    }
  })

  # ── Download ────────────────────────────────────────────────
  output$download_data <- downloadHandler(
    filename = function() paste0("VSDIS_", input$vehicle, "_", Sys.Date(), ".csv"),
    content  = function(file) write.csv(filtered_data(), file, row.names = FALSE)
  )
}

# ── Launch ───────────────────────────────────────────────────
shinyApp(ui, server)

