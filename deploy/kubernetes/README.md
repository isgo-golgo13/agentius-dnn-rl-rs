# Kubernetes delivery (reserved)

This directory is reserved for the Kubernetes package, added in a later
iteration:

```
deploy/kubernetes/
├── operator/        # kube-rs operator that packages the chart
└── chart/
    ├── values.yaml          # core, common
    ├── values-prod.yaml     # thin overlay
    ├── values-nonprod.yaml  # thin overlay
    └── templates/
        ├── _helpers.tpl
        ├── app.yaml            # Deployment + Namespace
        ├── app-service.yaml    # Service + Gateway API route
        ├── app-config.yaml     # ConfigMaps
        ├── app-storage.yaml    # PVC / StorageClass
        ├── app-secrets.yaml    # cert-manager Issuer + Certificate
        ├── app-scaling.yaml    # VPA / HPA / KEDA
        ├── app-resources.yaml  # limits + ResourceQuota
        └── app-metrics.yaml    # OTEL
```

Nothing here is deployable yet.
