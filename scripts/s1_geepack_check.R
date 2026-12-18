#!/usr/bin/env Rscript
# Cross-check the primary M0 GEE (exchangeable working correlation) with geepack
# Usage: CHARLS_BASE=. Rscript s1_geepack_check.R
suppressPackageStartupMessages(library(geepack))
base <- Sys.getenv("CHARLS_BASE", ".")
d  <- read.csv(file.path(base, "charls_cesd_2011_2023_v4_solid.csv"), stringsAsFactors = FALSE,
               colClasses = c(ID12 = "character"))
ce <- read.csv(file.path(base, "v4_cov_extra.csv"), stringsAsFactors = FALSE,
               colClasses = c(ID12 = "character"))
d <- merge(d, ce, by = "ID12", all.x = TRUE, sort = FALSE)
d$female <- as.numeric(d$sex == 2)
d$edu4   <- factor(d$edu4)
d$wave   <- factor(d$wave)
d$imonth <- factor(d$imonth)
d$city   <- factor(d$city)
fit <- geeglm(cesd ~ solid_cook + age + female + edu4 + urban + wave + imonth + city,
              id = factor(ID12), data = d, family = gaussian, corstr = "exchangeable")
s <- summary(fit)$coefficients
cat(sprintf("M0 geepack exchangeable: beta(solid_cook)=%.4f SE=%.4f  n=%d\n",
            s["solid_cook", "Estimate"], s["solid_cook", "Std.err"], nrow(d)))
